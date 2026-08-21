# -*- coding: utf-8 -*-
"""
================================================================================
 femlib.config -- CONFIGURATION ENUMS, RUN CONFIG, AND THE VALIDITY ORACLE
================================================================================

WHY THIS MODULE EXISTS
----------------------
This solver offers many independent choices: the variational formulation, the
element pair, the mesh type, the time integrator, the physics modules, the
turbulence closure.  Multiplied out, that is on the order of ten thousand
possible configurations.

Most of them are WRONG -- not merely inaccurate, but mathematically
inadmissible.  Asking for the penalty formulation together with a Taylor-Hood
element pair, for example, is a contradiction: the penalty method eliminates
pressure as an unknown, while Taylor-Hood exists precisely to interpolate it.  A
solver that silently accepted that request would produce numbers, and the
numbers would be meaningless.

So this module does two things:

  1.  It names every choice explicitly, as an enum, so a typo is an error rather
      than a surprise.
  2.  It implements a VALIDITY ORACLE: a set of rules, each carrying a citation
      and a human-readable reason, that classifies a configuration as valid,
      valid-with-warnings, or rejected.

The oracle is not defensive programming for its own sake.  It encodes the
accumulated hard-won knowledge of the field -- the inf-sup condition, the
distinction between steady and intrinsically unsteady physics, the regime of
validity of a turbulence model -- in a form the machine can check.  For a
learning project, that arguably teaches more than any single physics module:
every rejection message explains a piece of theory at the moment it becomes
relevant.

DESIGN NOTE ON ERRORS VERSUS WARNINGS
-------------------------------------
The distinction is deliberate and worth stating:

  ERROR   the configuration is mathematically inadmissible or self-contradictory.
          The run is refused.  Example: LES with a steady solver -- LES resolves
          time-dependent eddies, so a steady LES is a category error.

  WARNING the configuration is admissible and will run, but the result must be
          interpreted with care.  Example: any LES in two dimensions.  It will
          produce a converged answer; that answer is a numerics demonstration
          rather than a turbulence prediction, for reasons given in the message.

Refusing to run a warned case would be paternalistic; running an errored case
would be dishonest.  Both are recorded in the run header so that the log of any
result carries its own caveats.

References
----------
[GreshoSani00]  inf-sup condition, spurious pressure modes
[ZTN14]         penalty method, stable element pairs
[HughesFranca86] PSPG as the legitimiser of equal-order interpolation
[Kraichnan67]   the 2-D inverse cascade -- why 2-D LES is not 3-D LES
[Menter03]      SST validity range
[Sagaut06]      LES filtering and its assumptions

Author: Ali Malakouti Khah
================================================================================
"""

from dataclasses import dataclass, field, asdict, fields as dc_fields
from enum import Enum
from typing import List, Optional, Tuple

from . import references as R


# =============================================================================
#  SECTION 1 -- ENUMERATED CHOICES
# =============================================================================
#  Every user-facing choice is an enum rather than a bare string.  Two reasons:
#  a mistyped string fails at configuration time instead of deep inside an
#  assembly loop, and the enum's docstring is the natural place to record what
#  each option MEANS and where it comes from.
# -----------------------------------------------------------------------------

class NumericalMethod(Enum):
    """Which discretisation solves the governing equations.

    This is the FIRST choice a user makes, because it decides which of the other
    choices are even meaningful.  The two paths share the governing equations,
    the geometry registry and the mesh generator, and nothing below that:

        FEM   unknowns at NODES, physics inside elements.  ``femlib.fem``.
              Pressure stability is a property of the velocity/pressure ELEMENT
              PAIR -- the inf-sup (LBB) condition.  Cured by enriching the
              velocity space.
        FVM   unknowns at CELL CENTRES, physics across faces.  ``femlib.fvm``.
              Collocated storage admits the same chequerboard pressure mode, and
              the cure is unrelated: reconstruct the face mass flux from the
              interpolated momentum equation so it carries an explicit
              (p_P - p_N)/d term.  [RhieChow83]

    ONE DISEASE, TWO UNRELATED CURES.  That contrast is the reason both methods
    are carried rather than one being chosen: the same instability, described by
    an abstract stability condition on one side and repaired by a concrete flux
    formula on the other.  Neither path is a fallback for the other, and results
    from both are compared on the same benchmarks so the comparison is of
    METHODS rather than of implementations.

    WHAT IS AVAILABLE PER METHOD IS NOT A MATTER OF OPINION, and it is not
    recorded here.  ``femlib.capabilities`` holds it, member by member, with the
    obstacle named for anything absent -- because an enum member is not an
    implementation, and this project has already had that gap three times
    (BDF2, four turbulence models, and the Q2/P1dc pressure space).
    """
    FEM = "fem"
    FVM = "fvm"


class Formulation(Enum):
    """Variational formulation for the incompressible constraint.

    The incompressibility constraint  div(u) = 0  can be imposed in several
    genuinely different ways, and the choice determines whether pressure is an
    unknown, whether the system is definite, and which element pairs are legal.

    PENALTY
        Replace the constraint by  p = -lambda*div(u)  with large lambda, then
        eliminate p entirely.  Gives a positive-definite velocity-only system.
        Requires selective reduced integration to avoid volumetric locking.
        [ZTN14 Ch.4, Eq. 4.32] [ReddyGartling10]

    MIXED
        Carry (u, p) as independent unknowns.  Produces a saddle-point system
        whose zero pressure-pressure block makes it indefinite, and which is
        therefore subject to the inf-sup (LBB) condition: only certain element
        pairs are stable.  [GreshoSani00] [Elman14]

    SUPG_PSPG
        Stabilised equal-order formulation.  SUPG stabilises convection; PSPG
        adds a pressure-gradient least-squares term that circumvents inf-sup, so
        equal-order interpolation (Q1/Q1) becomes admissible.
        [BrooksHughes82] [HughesFranca86]

    GLS
        Galerkin/least-squares: adds the least-squares form of the full residual
        rather than only the streamline part.  Contains SUPG/PSPG as a special
        case.  [HughesMallet86]

    VMS
        Variational multiscale.  Splits the solution into resolved and unresolved
        scales and models the unresolved part; recovers stabilisation from a
        variational principle rather than adding it ad hoc.  With a
        residual-based subgrid model this doubles as an LES.
        [Hughes95] [Bazilevs07]

    PROJECTION
        Fractional-step / Chorin projection: advance momentum ignoring the
        constraint, solve a pressure Poisson equation, then correct the velocity
        to be discretely divergence-free.  [Chorin68]

    ARTIFICIAL_COMPRESSIBILITY
        Relax the constraint with an artificial equation of state
        (1/beta) dp/dt + div(u) = 0.  The low-Mach route to compressible flow;
        keeps almost all of the incompressible machinery.  [Chorin67] [Turkel87]

        Discretely this puts a pressure mass matrix M_p/(beta*dt) on the
        pressure-pressure block that MIXED leaves at zero.  Verified consequences,
        on Taylor-Green with an exact solution:

          * As beta*dt grows the constraint is recovered EXACTLY, not
            approximately: max|div u| fell 1.4e-08, 1.4e-10, 1.4e-12, 1.4e-14
            across four decades of beta, and at beta = 1e4 the P2/P1 velocity and
            pressure errors match MIXED to four digits (1.020e-05, 5.942e-03).
          * The pressure level is fixed by the M_p block, so NO pressure pin is
            needed -- verified: 3.998e-05 velocity error with no pinned node,
            where MIXED requires one.

        WHAT IT DOES NOT DO, measured rather than assumed.  It is tempting to say
        the non-zero (2,2) block "circumvents inf-sup" the way PSPG does.  It does
        not.  On equal-order P1/P1 it makes the system NONSINGULAR where MIXED is
        exactly singular -- but the pressure is still wrong, and the error does
        NOT converge: 1.26e+06, 14.8, 14.4 at h = 0.12, 0.06, 0.03, stalling at
        O(10) while the velocity converges cleanly (1.9e-02, 9.5e-03, 2.5e-03).
        A non-convergent pressure error under refinement is the signature of a
        genuine inf-sup violation, not of under-resolution.  PSPG on the same
        pair gives 1.7e-01, some 85x better, because it adds a consistent
        pressure-gradient least-squares term rather than merely a mass matrix.

        So: use it on an LBB-STABLE pair, for the pseudo-transient path to a
        steady state and to avoid pinning the pressure.  For equal-order
        interpolation use SUPG_PSPG.
    """
    PENALTY = "penalty"
    MIXED = "mixed"
    SUPG_PSPG = "supg_pspg"
    GLS = "gls"
    VMS = "vms"
    PROJECTION = "projection"
    ARTIFICIAL_COMPRESSIBILITY = "artificial_compressibility"


class ElementPair(Enum):
    """Velocity/pressure interpolation pair.

    Notation: Q = quadrilateral, P = triangle; the digit is the polynomial
    order; P0 means element-wise constant (discontinuous).

    The inf-sup (LBB) condition restricts which pairs are stable in a MIXED
    formulation.  The rule of thumb is that pressure should be one order lower
    than velocity [ReddyGartling10], and equal-order pairs need PSPG-type
    stabilisation to be admissible [HughesFranca86].

    Q1_Q0     bilinear velocity, constant pressure.  NOT inf-sup stable; this is
              what the penalty + reduced-integration formulation is algebraically
              equivalent to.  [ZTN14]
    Q1_Q1     equal-order bilinear.  NOT inf-sup stable on its own -- produces
              the classic chequerboard pressure mode.  Legal only with PSPG.
    Q2_Q1     Taylor-Hood: biquadratic velocity, bilinear pressure.  Inf-sup
              STABLE; the canonical trustworthy-pressure choice.  [TaylorHood73]
    Q2_P1DC   biquadratic velocity, discontinuous linear pressure.  Stable, with
              element-wise mass conservation.
    P1_P1     equal-order linear triangles.  Needs PSPG.
    P2_P1     Taylor-Hood on triangles.  Inf-sup stable.
    P1B_P1    MINI element: linear velocity enriched with an interior bubble
              function, linear pressure.  The cheapest inf-sup-stable triangular
              pair.  MEASURED on the cylinder benchmark at h = 0.014, the
              chequerboard indicator (max node-to-neighbour pressure deviation,
              normalised) falls 1.145 -> 0.137 relative to plain P1/P1, and the
              pressure drop across the cylinder goes 0.595 -> 0.127 against a
              reference 0.1174.  Note that plain P1/P1 still CONVERGES and still
              gives a plausible drag: inf-sup failure corrupts the PRESSURE, it
              does not necessarily break the solve, which is exactly why it is
              easy to miss.
              function, linear pressure.  The cheapest stable triangular pair.
    """
    Q1_Q0 = "Q1/Q0"
    Q1_Q1 = "Q1/Q1"
    Q2_Q1 = "Q2/Q1"
    Q2_P1DC = "Q2/P1dc"
    P1_P1 = "P1/P1"
    P2_P1 = "P2/P1"
    P1B_P1 = "P1b/P1"


class FvmCoupling(Enum):
    """Pressure-velocity coupling algorithm for the FINITE VOLUME path.

    The finite volume counterpart of ``Formulation``: where the FEM path chooses
    how the incompressibility constraint enters the variational form, the FVM
    path chooses how the pressure correction is derived from discrete continuity.
    Neither enum has any meaning for the other method, which is why they are
    separate rather than merged -- and ``capabilities.METHOD_SPECIFIC`` records
    that, so selecting an element pair under FVM is reported as NOT APPLICABLE
    rather than as unimplemented.

    SIMPLE
        Semi-Implicit Method for Pressure-Linked Equations.  Predict momentum at
        the current pressure, correct with a pressure-correction Poisson
        equation, update so the face fluxes are exactly divergence-free.  Drops
        the neighbour-velocity corrections, which is why it needs pressure
        under-relaxation.  [Patankar80_FVM]
    SIMPLEC
        SIMPLE-Consistent: retains those neighbour terms, which removes the
        pressure under-relaxation factor.  A change to the correction equation
        alone.  [VanDoormaal84]
    PISO
        Pressure-Implicit with Splitting of Operators: a predictor and two
        correctors, converging a TRANSIENT step without an outer iteration.
        Requires a physical time derivative in the face assembly.  [Issa86]
    PIMPLE
        PISO inside a SIMPLE outer loop: PISO's accuracy per step with SIMPLE's
        robustness at large Courant number.  Presupposes PISO.

    Note the ordering constraint this encodes: PISO and PIMPLE are transient
    algorithms, so they cannot precede FVM transient support.  SIMPLEC can.
    """
    SIMPLE = "simple"
    SIMPLEC = "simplec"
    PISO = "piso"
    PIMPLE = "pimple"


class StreamwiseEnds(Enum):
    """How the two streamwise (x) ends of the domain are treated.

    NOT a cosmetic option.  For a fully-developed flow the choice decides whether
    the intended problem is being solved at all.

    INFLOW_OUTFLOW
        A prescribed inlet profile and a traction-free ("do-nothing") outlet.
        Correct for a developing flow past an obstacle -- the cylinder, the
        backward step -- where the two ends really are different.
    TRACTION_FREE
        Both ends left traction-free, the flow driven by a body force.  What the
        channel gate used, and it INVENTS a boundary where the physics has none.
        Retained because the invention is only harmful for some operators, and
        the contrast is the evidence: see below.
    PERIODIC
        The two ends IDENTIFIED, dof by dof, so the domain closes on itself.
        This is what a fully-developed channel actually is.
        [``assembly.periodic_pairs_x``]

    WHY THIS MATTERS, MEASURED.  Constant viscosity, body-force-driven plane
    channel, against the exact parabola u = fx/(2mu) y (H-y), P2 elements
    (``femlib.verification.operators``):

        ends            Laplacian    stress-divergence
        traction-free   4.1e-14      6.5e-02, NOT converging under refinement
        periodic        1.6e-14      2.8e-14

    The Laplacian form survives traction-free ends only by luck: its natural
    condition mu dv/dx = 0 happens to be true for this flow.  The physically
    correct stress-divergence form imposes mu(dv/dx + du/dy) = 0 there, i.e. ZERO
    WALL SHEAR -- the largest term present.  So the correct operator is the one
    that fails on the invented boundary, and the cure is to stop inventing it.

    THE PRESSURE LEVEL.  PERIODIC removes the outflow, so nothing sets the
    pressure datum and it must be pinned, exactly as for an enclosed cavity.
    The driving is then the body force rather than a pressure drop, which is also
    why the pressure itself may be identified directly -- a run driven by a mean
    pressure GRADIENT would need the constraint to carry a jump, which
    ``periodic_pairs_x`` does not do.

    FVM has no counterpart yet: the identification is written against the FEM dof
    numbering, and the finite volume path would need the same thing done to its
    face connectivity.

    Reference: [ZTN14] for the constraint-matrix form.
    """
    INFLOW_OUTFLOW = "inflow_outflow"
    TRACTION_FREE = "traction_free"
    PERIODIC = "periodic"


class ViscousOperator(Enum):
    """Which discrete form of the viscous term the FEM path assembles.

    THIS IS A REAL CHOICE ONLY WHEN THE VISCOSITY VARIES, and when it does the
    choice is not a preference -- one of the two is wrong.

        LAPLACIAN          INT mu grad w : grad u
        STRESS_DIVERGENCE  INT mu (grad w + grad w^T) : grad u

    The difference is  INT mu grad w : grad u^T, which for CONSTANT mu integrates
    to -INT mu (div w)(div u) plus a boundary term and vanishes identically for a
    divergence-free field.  So with uniform viscosity the two operators are
    interchangeable and the Laplacian form is preferred: it is cheaper and it
    decouples the velocity components.

    With a variable viscosity they are different equations.  MEASURED on a
    manufactured solution with mu(y) = 1 + 60 exp(y), P2, Stokes limit
    (``femlib.verification.operators``): each operator converges at full order
    against its OWN source (3.04 and 2.99 in L2), and the Laplacian form against
    the PHYSICAL source gives L2 order **-0.04** with the finest error 1.056x the
    coarsest -- it does not converge at all.

    WHERE THIS BITES.  Any run with a spatially varying mu: every turbulence
    closure (nu_t/nu ~ 60 varying as kappa*y across the first few elements), a
    two-phase interface, and any non-Newtonian rheology.  The turbulent channel
    driver ran the Laplacian form for the whole project because ``picard_solve``
    did not expose the flag, and the claim that this mattered sat in a docstring
    unmeasured until the study above was written.

    FVM has no counterpart: the finite volume diffusion flux is built from the
    face-normal gradient with an explicit non-orthogonal correction, so the
    Laplacian/stress-divergence distinction does not arise in the same form.

    Reference: [GreshoSani00] for both weak forms and the boundary terms each one
    implies.
    """
    LAPLACIAN = "laplacian"
    STRESS_DIVERGENCE = "stress_divergence"


class MeshType(Enum):
    """Mesh topology and cell shape.

    STRUCTURED_QUAD
        Tensor-product quadrilaterals with graded spacing.  Cheapest, highest
        quality per degree of freedom, and trivially indexable -- but it can
        only fit simple geometries.
    UNSTRUCTURED_QUAD
        Quadrilaterals without a tensor-product index.  Fits curved boundaries
        better; harder to generate well.
    STRUCTURED_TRI
        Quadrilaterals split diagonally into triangles.  Retains structure while
        allowing triangular elements.
    UNSTRUCTURED_TRI
        Delaunay triangulation of a size-graded point cloud.  The most flexible
        option and the only practical one for genuinely complex boundaries.
        [Delaunay34] [Shewchuk02] [Persson04]
    """
    STRUCTURED_QUAD = "structured_quad"
    UNSTRUCTURED_QUAD = "unstructured_quad"
    STRUCTURED_TRI = "structured_tri"
    UNSTRUCTURED_TRI = "unstructured_tri"


class Geometry(Enum):
    """Computational domain.

    A single geometry cannot serve the whole solver: verification needs domains
    for which exact or reference answers exist, and those are different domains.
    Hence a registry.

    CYLINDER_CHANNEL
        PRIMARY geometry.  Schafer-Turek benchmark: channel 2.2 x 0.41 with a
        cylinder of diameter 0.1 centred at (0.2, 0.2), deliberately off-centre
        so shedding is triggered rather than held by symmetry.  Chosen as primary
        because a CURVED boundary makes the element order matter (Q1 approximates
        the circle by a polygon, Q2 curves), and because separation is predicted
        rather than pinned by a corner -- so turbulence models actually
        differentiate.  Published drag/lift/Strouhal at Re=20 and Re=100.
        [SchaferTurek96]
    BLOCK_CHANNEL
        SECONDARY geometry.  The square block of the earlier solvers in this
        project; retained for continuity and as the sharp-corner contrast.
        [Ateshian18]
    LID_CAVITY
        Lid-driven cavity.  No inflow/outflow, so it isolates the
        convection-diffusion-pressure coupling.  Ghia reference data.  [Ghia82]
    BACKWARD_STEP
        Backward-facing step: separation and reattachment plus a test of the
        outflow condition.  [Gartling90]
    PLANE_CHANNEL
        Plain channel, no obstacle.  Used for the Poiseuille verification and
        for turbulent channel / log-law verification.
    UNIT_SQUARE
        Unit square with no obstacle.  The natural domain for MMS, where the
        geometry should contribute nothing and only the discretisation is under
        test.
    BUBBLE_CHANNEL
        Rising-bubble benchmark domain (1 x 2 with a circular bubble of radius
        0.25 at (0.5, 0.5)).  Reference values for circularity, centre of mass
        and rise velocity.  [Hysing09]
    """
    CYLINDER_CHANNEL = "cylinder_channel"
    BLOCK_CHANNEL = "block_channel"
    LID_CAVITY = "lid_cavity"
    BACKWARD_STEP = "backward_step"
    PLANE_CHANNEL = "plane_channel"
    UNIT_SQUARE = "unit_square"
    BUBBLE_CHANNEL = "bubble_channel"


class TimeScheme(Enum):
    """Temporal discretisation.

    STEADY
        No time derivative.  Solve the steady equations directly, using
        pseudo-transient continuation as a globalisation device.
        [KellyKeyes98]
    BACKWARD_EULER
        First-order implicit, unconditionally stable, strongly damping.  Robust
        but the damping attenuates the physics an unsteady run wants to capture.
    BDF2
        Second-order implicit, still unconditionally stable, much less damping.
        The default unsteady choice.
    CRANK_NICOLSON
        Second-order, non-dissipative.  Accurate but can ring on sharp
        transients.
    GENERALIZED_ALPHA
        Second-order with a tunable amount of high-frequency damping: damp the
        unresolved scales without damping the resolved ones.  The preferred
        scheme for LES.  [Jansen00]
    """
    STEADY = "steady"
    BACKWARD_EULER = "backward_euler"
    BDF2 = "bdf2"
    CRANK_NICOLSON = "crank_nicolson"
    GENERALIZED_ALPHA = "generalized_alpha"


class TurbulenceModel(Enum):
    """Turbulence closure.

    Ordered as a deliberate pedagogical ladder: each model repairs a specific
    defect of the one before it.

    NONE            laminar; no model.  Correct for Re below roughly 1000 here.
    MIXING_LENGTH   algebraic, zero transport equations.  The eddy-viscosity idea
                    at its barest; shows why transport equations became
                    necessary.  [Prandtl25]
    SPALART_ALLMARAS  one equation for nu_tilde.  Aerodynamic pedigree.
                    [SpalartAllmaras94]
    SA_NEG          the negative-nu_tilde-robust SA variant.  [Allmaras12]
    K_EPSILON       two equations; excellent in free shear, POOR near walls --
                    the defect that motivated k-omega.  Needs wall functions.
                    [LaunderSpalding74]
    K_OMEGA         two equations; accurate near walls and integrable to the
                    wall, but sensitive to free-stream omega.  [Wilcox88]
    K_OMEGA_SST     blends k-omega (walls) with k-epsilon (free stream) and adds
                    the shear-stress limiter that lets it predict separation.
                    The industrial standard.  [Menter94] [Menter03]
    SMAGORINSKY     LES: nu_sgs = (Cs*Delta)^2*|S|, constant Cs.  MEASURED
                    near-wall exponent 0.000, against the physically required 3
                    -- hence the two entries that follow.  [Smagorinsky63]
    SMAGORINSKY_VAN_DRIEST  Smagorinsky with the length scale damped by
                    (1 - exp(-y+/A+)).  Forces the wall limit by construction
                    rather than deriving it, and needs y+ and therefore u_tau,
                    which a genuine LES does not otherwise require.
                    [VanDriest56]
    DYNAMIC_SMAGORINSKY  Cs computed from the resolved field via a test filter,
                    removing the tuned constant.  [Germano91] [Lilly92]
    WALE            LES with correct O(y^3) near-wall behaviour and no dynamic
                    procedure -- MEASURED exponent 3 from the velocity-gradient
                    algebra alone, with no wall distance.  [NicoudDucros99]
    VREMAN          LES built from invariants of the gradient tensor so that
                    nu_t vanishes for a wide class of laminar flows, which
                    Smagorinsky does not -- so it does not damp transition
                    artificially.  [Vreman04]
    VMS_LES         residual-based variational multiscale LES: stabilisation and
                    subgrid model from one principle.  The natural LES for a
                    stabilised FEM code, and the recommended choice.
                    [Bazilevs07]
    DDES            delayed detached-eddy simulation on SST: RANS near walls, LES
                    away, with a shielding function that prevents grid-induced
                    separation.  [Spalart06]

    A CAVEAT THAT GOVERNS INTERPRETATION.  Every LES/DES model above assumes the
    three-dimensional forward energy cascade.  Two-dimensional turbulence has an
    INVERSE cascade [Kraichnan67], so a 2-D LES is not an approximate 3-D LES --
    it applies a model against its own premise.  The oracle warns accordingly.
    RANS models are less compromised: they model a statistical average, and 2-D
    RANS of a nominally 2-D mean flow is defensible.

    WHICH OF THESE EXIST is recorded in ``femlib.capabilities``, not here, and
    the two must not be conflated.  At the time of writing four members are
    specifications rather than implementations (SA_NEG, K_OMEGA,
    DYNAMIC_SMAGORINSKY, VMS_LES, DDES), and two members were ADDED to this enum
    because the classes existed in ``turbulence/les.py`` and no enum member
    reached them -- SMAGORINSKY_VAN_DRIEST and VREMAN were implemented and
    unselectable.  The mismatch ran in both directions, which is the argument for
    keeping availability in a registry with a coverage gate rather than in a
    docstring.
    """
    NONE = "none"
    MIXING_LENGTH = "mixing_length"
    SPALART_ALLMARAS = "spalart_allmaras"
    SA_NEG = "sa_neg"
    K_EPSILON = "k_epsilon"
    K_OMEGA = "k_omega"
    K_OMEGA_SST = "k_omega_sst"
    SMAGORINSKY = "smagorinsky"
    SMAGORINSKY_VAN_DRIEST = "smagorinsky_van_driest"
    DYNAMIC_SMAGORINSKY = "dynamic_smagorinsky"
    WALE = "wale"
    VREMAN = "vreman"
    VMS_LES = "vms_les"
    DDES = "ddes"


class PhysicsModule(Enum):
    """Optional physics coupled to the flow.

    HEAT            energy equation; optional Boussinesq buoyancy back-coupling.
    SPECIES         passive or reacting scalar transport.  [BirdStewart07]
    LEVEL_SET       two-phase interface as the zero contour of a smooth
                    function.  [OsherSethian88] [Olsson05]
    VOF             two-phase via volume fraction; mass-conservative by
                    construction.  [HirtNichols81]
    POROUS          Darcy-Brinkman-Forchheimer momentum sink.
    MHD             Lorentz-force coupling.  [Davidson01]
    FSI             rigid-body motion of the obstacle; vortex-induced vibration.
                    [TurekHron06] [Williamson04]
    CONJUGATE_HEAT  conduction in a solid subdomain coupled to fluid convection.
    PARTICLES       one-way-coupled Lagrangian particle tracking.
    ADJOINT         adjoint sensitivity of an objective to parameters or shape.
                    [Giles00] [Othmer08]
    """
    HEAT = "heat"
    SPECIES = "species"
    LEVEL_SET = "level_set"
    VOF = "vof"
    POROUS = "porous"
    MHD = "mhd"
    FSI = "fsi"
    CONJUGATE_HEAT = "conjugate_heat"
    PARTICLES = "particles"
    ADJOINT = "adjoint"


class LinearSolver(Enum):
    """Linear-system solution strategy.

    SPSOLVE
        Sparse LU direct solve.  Robust, no tuning, exact to round-off.  The
        default and the course-compliant choice.  Cost grows superlinearly, so it
        becomes the bottleneck for long transient runs.  [Davis06]
    GMRES_ILU
        GMRES with incomplete-LU preconditioning.  Opt-in for large transient
        runs (LES, bubble dynamics) where repeated factorisation dominates the
        cost.  Introduces a solver tolerance, which must be tighter than the
        nonlinear tolerance or it pollutes the outer iteration.  [Saad03]
    """
    SPSOLVE = "spsolve"
    GMRES_ILU = "gmres_ilu"


class CouplingStrategy(Enum):
    """How the flow and the auxiliary physics are advanced relative to each other.

    SEGREGATED
        Solve each field in turn, iterating until all stop moving.  Smaller,
        better-conditioned systems; more outer iterations.  The standard
        engineering compromise.
    MONOLITHIC
        Solve all fields in one system.  Fewer iterations, much larger and
        worse-conditioned matrix.
    ONE_WAY
        Solve the flow, then the auxiliary field on the frozen flow.  Correct
        ONLY when the auxiliary field does not affect the momentum -- a passive
        scalar, say.  Cheapest, and wrong if misapplied.
    """
    SEGREGATED = "segregated"
    MONOLITHIC = "monolithic"
    ONE_WAY = "one_way"


# =============================================================================
#  SECTION 2 -- DERIVED PROPERTIES OF THE ENUMERATED CHOICES
# =============================================================================
#  The oracle needs to ask structural questions: is this element pair
#  triangular?  does this formulation carry pressure as an unknown?  is this
#  turbulence model scale-resolving?  Encoding those properties in one place
#  keeps the rules readable and prevents the same fact being restated (and
#  eventually contradicted) in several rules.
# -----------------------------------------------------------------------------

#  Element pairs built on triangles rather than quadrilaterals.
TRIANGULAR_PAIRS = {
    ElementPair.P1_P1, ElementPair.P2_P1, ElementPair.P1B_P1,
}

#  Element pairs built on quadrilaterals.
QUAD_PAIRS = {
    ElementPair.Q1_Q0, ElementPair.Q1_Q1, ElementPair.Q2_Q1, ElementPair.Q2_P1DC,
}

#  Pairs that satisfy the inf-sup (LBB) condition and are therefore admissible
#  in a MIXED formulation without additional pressure stabilisation.
#  [GreshoSani00] [ZTN14 Fig. 4.20] [TaylorHood73]
INF_SUP_STABLE_PAIRS = {
    ElementPair.Q2_Q1, ElementPair.Q2_P1DC, ElementPair.P2_P1, ElementPair.P1B_P1,
}

#  Equal-order pairs: velocity and pressure interpolated identically.  These
#  FAIL inf-sup and are legal only with a pressure-stabilised formulation
#  (PSPG/GLS/VMS).  [HughesFranca86]
EQUAL_ORDER_PAIRS = {
    ElementPair.Q1_Q1, ElementPair.P1_P1,
}

#  Formulations that carry pressure as an independent unknown.  The penalty
#  method does not: it eliminates pressure, recovering it in post-processing.
PRESSURE_CARRYING_FORMULATIONS = {
    Formulation.MIXED, Formulation.SUPG_PSPG, Formulation.GLS, Formulation.VMS,
    Formulation.PROJECTION, Formulation.ARTIFICIAL_COMPRESSIBILITY,
}

#  Formulations that include a pressure-stabilising term, and hence legitimise
#  equal-order interpolation.
PRESSURE_STABILIZED_FORMULATIONS = {
    Formulation.SUPG_PSPG, Formulation.GLS, Formulation.VMS,
}

#  Scale-resolving closures: they represent time-dependent eddies explicitly and
#  are therefore meaningless in a steady computation.
SCALE_RESOLVING_MODELS = {
    TurbulenceModel.SMAGORINSKY, TurbulenceModel.SMAGORINSKY_VAN_DRIEST,
    TurbulenceModel.DYNAMIC_SMAGORINSKY,
    TurbulenceModel.WALE, TurbulenceModel.VREMAN,
    TurbulenceModel.VMS_LES, TurbulenceModel.DDES,
}

#  Closures whose length scale is damped by an explicit function of y+, and which
#  therefore need u_tau -- a quantity a genuine LES does not otherwise compute.
#  Kept as a set rather than a flag because it is the honest way to state what
#  separates van Driest from WALE: not accuracy, but what each needs to know.
YPLUS_DEPENDENT_MODELS = {
    TurbulenceModel.MIXING_LENGTH, TurbulenceModel.SMAGORINSKY_VAN_DRIEST,
}

#  RANS closures: they model a statistical average and may be run steady.
RANS_MODELS = {
    TurbulenceModel.MIXING_LENGTH, TurbulenceModel.SPALART_ALLMARAS,
    TurbulenceModel.SA_NEG, TurbulenceModel.K_EPSILON,
    TurbulenceModel.K_OMEGA, TurbulenceModel.K_OMEGA_SST,
}

#  Closures that solve one or more transport equations (as opposed to algebraic
#  models).  Used to report the true unknown count.
TRANSPORT_TURBULENCE_MODELS = {
    TurbulenceModel.SPALART_ALLMARAS: 1,
    TurbulenceModel.SA_NEG: 1,
    TurbulenceModel.K_EPSILON: 2,
    TurbulenceModel.K_OMEGA: 2,
    TurbulenceModel.K_OMEGA_SST: 2,
    TurbulenceModel.DDES: 2,          # DDES here is built on SST
}

#  Physics modules that are intrinsically time-dependent: they transport an
#  interface or integrate an equation of motion, so a steady solve is a category
#  error rather than an approximation.
INTRINSICALLY_UNSTEADY_PHYSICS = {
    PhysicsModule.LEVEL_SET, PhysicsModule.VOF, PhysicsModule.PARTICLES,
}

#  Physics modules that feed back into the momentum equation (two-way coupling),
#  so ONE_WAY coupling would be incorrect for them.
MOMENTUM_COUPLED_PHYSICS = {
    PhysicsModule.LEVEL_SET, PhysicsModule.VOF, PhysicsModule.POROUS,
    PhysicsModule.MHD, PhysicsModule.FSI,
}

#  Geometries with a curved boundary, where the element ORDER changes the
#  geometric representation (Q1 gives a polygon, Q2 curves).
CURVED_GEOMETRIES = {
    Geometry.CYLINDER_CHANNEL, Geometry.BUBBLE_CHANNEL,
}

#  Geometry -> the mesh types that can actually represent it.  A tensor-product
#  structured quad mesh cannot fit a circular boundary without either cutting
#  cells or mapping, so the cylinder is restricted to triangles.
GEOMETRY_MESH_SUPPORT = {
    Geometry.CYLINDER_CHANNEL: {MeshType.UNSTRUCTURED_TRI,
                                MeshType.UNSTRUCTURED_QUAD},
    Geometry.BUBBLE_CHANNEL: {MeshType.STRUCTURED_QUAD, MeshType.STRUCTURED_TRI,
                              MeshType.UNSTRUCTURED_TRI},
    Geometry.BLOCK_CHANNEL: {MeshType.STRUCTURED_QUAD, MeshType.STRUCTURED_TRI,
                             MeshType.UNSTRUCTURED_TRI},
    Geometry.LID_CAVITY: {MeshType.STRUCTURED_QUAD, MeshType.STRUCTURED_TRI,
                          MeshType.UNSTRUCTURED_TRI},
    Geometry.BACKWARD_STEP: {MeshType.STRUCTURED_QUAD, MeshType.STRUCTURED_TRI,
                             MeshType.UNSTRUCTURED_TRI},
    Geometry.PLANE_CHANNEL: {MeshType.STRUCTURED_QUAD, MeshType.STRUCTURED_TRI,
                             MeshType.UNSTRUCTURED_TRI},
    Geometry.UNIT_SQUARE: {MeshType.STRUCTURED_QUAD, MeshType.STRUCTURED_TRI,
                           MeshType.UNSTRUCTURED_TRI},
}

#  Mesh type -> the cell shape it produces, so element/mesh compatibility can be
#  checked without enumerating every pair.
MESH_CELL_SHAPE = {
    MeshType.STRUCTURED_QUAD: "quad",
    MeshType.UNSTRUCTURED_QUAD: "quad",
    MeshType.STRUCTURED_TRI: "tri",
    MeshType.UNSTRUCTURED_TRI: "tri",
}

#  Below this Reynolds number the flow in these geometries is laminar, and
#  invoking a turbulence model adds eddy viscosity to a flow that has none.
#  The threshold is deliberately generous: transition in a channel with a bluff
#  obstacle is gradual and geometry-dependent, so this is a warning boundary
#  rather than a physical constant.  [Pope00]
LAMINAR_RE_CEILING = 1000.0


# =============================================================================
#  SECTION 3 -- VALIDATION MESSAGES
# =============================================================================

@dataclass
class Issue:
    """One finding from the validity oracle.

    Attributes
    ----------
    severity : str
        Either ``"error"`` (inadmissible; the run is refused) or ``"warning"``
        (admissible but requires careful interpretation).
    rule : str
        Short identifier of the rule that fired, for cross-referencing.
    message : str
        Explanation written for a reader who is learning: what is wrong, and WHY
        it is wrong, not merely that it is.
    citation : str or None
        Bibliography key supporting the rule, where one exists.  ``None`` marks a
        rule that follows from internal consistency rather than the literature.
    """
    severity: str
    rule: str
    message: str
    citation: Optional[str] = None

    def __str__(self):
        tag = "ERROR  " if self.severity == "error" else "WARNING"
        out = f"  [{tag}] ({self.rule}) {self.message}"
        if self.citation:
            out += f"\n            Reference: {R.cite(self.citation)}"
        return out


class ConfigurationError(Exception):
    """Raised when a configuration is mathematically inadmissible.

    Carries the full list of issues so the caller can report every problem at
    once rather than making the user re-run to discover the next one.
    """

    def __init__(self, issues):
        self.issues = issues
        errors = [i for i in issues if i.severity == "error"]
        lines = [f"configuration rejected: {len(errors)} error(s) found", ""]
        lines += [str(i) for i in issues]
        super().__init__("\n".join(lines))


# =============================================================================
#  SECTION 4 -- THE RUN CONFIGURATION
# =============================================================================

@dataclass
class RunConfig:
    """The complete specification of one solver run.

    Every field has a default that produces a valid, cheap, verifiable run: the
    laminar Schafer-Turek cylinder at Re = 20, steady, on an unstructured
    triangular mesh with the stabilised equal-order formulation.

    ON THE CHOICE OF DEFAULT FORMULATION.  The obvious default would be PENALTY
    with P1 triangles -- it is the cheapest combination and it is what the
    earlier solvers in this project used.  It is also WRONG: P1 gradients are
    constant, so the penalty term's "reduced" rule is not reduced and the element
    locks (see rule penalty/locking; the MMS harness measures an L2 order of
    -0.27 for it).  SUPG_PSPG on the same mesh is verified at L2 = 1.95,
    H1 = 1.02, so that is the default instead.  The default configuration should
    be one whose answer is known and whose convergence rate has been measured.
    """

    # ---- numerical method -------------------------------------------------
    #  The FIRST choice, because it decides which of the rest are meaningful.
    #  FEM is the default because every physics module and every gate but one
    #  runs there; that is a statement about coverage, not about merit.
    method: NumericalMethod = NumericalMethod.FEM

    # ---- discretisation ---------------------------------------------------
    #  FEM-only.  Under FVM these are ignored, and the oracle says so rather
    #  than silently accepting a value it will not use -- an ignored setting that
    #  looks honoured is how a user comes to believe they tested something.
    formulation: Formulation = Formulation.SUPG_PSPG
    element: ElementPair = ElementPair.P1_P1
    #  FEM-only.  Defaults to the LAPLACIAN form because that keeps every
    #  verified constant-viscosity result bit-for-bit unchanged -- the two
    #  operators are algebraically identical there.  The oracle UPGRADES this to
    #  stress-divergence, with a reason, whenever the run has a variable
    #  viscosity, rather than leaving a silently wrong default in place.
    viscous_operator: ViscousOperator = ViscousOperator.LAPLACIAN

    #  Shared in principle, FEM-only in practice -- the identification is written
    #  against the FEM dof numbering.  Defaults to INFLOW_OUTFLOW because that is
    #  what the primary geometry (cylinder in a channel) is; the oracle warns when
    #  a fully-developed geometry is run with an invented boundary instead.
    streamwise_ends: StreamwiseEnds = StreamwiseEnds.INFLOW_OUTFLOW

    #  FVM-only, for the same reason and with the same treatment.
    fvm_coupling: FvmCoupling = FvmCoupling.SIMPLE

    #  Shared: fvm.mesh.build wraps fem.mesh.generate, so both paths consume the
    #  same geometry registry and the same cell shapes.
    mesh_type: MeshType = MeshType.UNSTRUCTURED_TRI
    geometry: Geometry = Geometry.CYLINDER_CHANNEL

    #  Target element size at the finest part of the mesh, as a fraction of the
    #  characteristic length.  Drives the mesh size function.
    mesh_size: float = 0.02
    #  Uniform refinement multiplier, used by grid-convergence studies.
    refine: float = 1.0

    # ---- physics ----------------------------------------------------------
    reynolds: float = 20.0
    turbulence: TurbulenceModel = TurbulenceModel.NONE
    physics: List[PhysicsModule] = field(default_factory=list)
    coupling: CouplingStrategy = CouplingStrategy.SEGREGATED

    # ---- stabilisation ----------------------------------------------------
    #  Multiplier on the SUPG/PSPG tau.  0 disables stabilisation, which is
    #  legitimate for an inf-sup stable pair on a mesh that resolves the flow --
    #  and is REQUIRED for a consistent discrete adjoint, because the Newton
    #  Jacobian omits the derivative of the (quadratic) SUPG term.
    tau_scale: float = 1.0

    # ---- FSI --------------------------------------------------------------
    #  m* = m / (rho_f pi D^2 / 4): structure mass over DISPLACED-fluid mass.
    #  For a circular cylinder the added mass equals the displaced mass, so m*
    #  is exactly the parameter that decides whether loose coupling can work at
    #  all -- below m* = 1 it is unconditionally unstable.  [Causin05]
    mass_ratio: float = 10.0
    damping_ratio: float = 0.01
    reduced_velocity: float = 5.0
    #  "explicit" (loose) or "aitken" (strong).  Loose is 4.7x cheaper and, at
    #  m* = 10, stable -- but measured 5.35% low on the response amplitude.
    fsi_coupling: str = "aitken"

    # ---- MHD --------------------------------------------------------------
    #  Rm = mu_0 sigma U L.  The implemented Lorentz coupling is QUASI-STATIC
    #  and needs Rm << 1; above that an induction equation is required.
    magnetic_reynolds: float = 1.0e-3
    hartmann_number: float = 0.0

    # ---- time -------------------------------------------------------------
    time_scheme: TimeScheme = TimeScheme.STEADY
    #  Spectral radius at infinite frequency for GENERALIZED_ALPHA: the factor
    #  by which one step multiplies a mode the time step cannot resolve.
    #  1 conserves it, 0 annihilates it in a single step.  0.5 is the usual LES
    #  choice.  Verified: the measured amplification equals this exactly.
    rho_inf: float = 0.5
    dt: float = 0.01
    t_end: float = 1.0

    # ---- nonlinear iteration ---------------------------------------------
    max_picard: int = 250
    tol_increment: float = 1.0e-5
    tol_residual: float = 1.0e-4
    #  Under-relaxation factor.  Adapted at run time from the residual trend;
    #  this is the initial value.  NOTE: the adaptive SCHEDULE is an engineering
    #  choice, not a textbook formula -- the literature gives the relaxation form
    #  but no closed-form adaptation law.  [ReddyGartling10] for the form only.
    omega0: float = 0.55

    # ---- linear algebra ---------------------------------------------------
    linear_solver: LinearSolver = LinearSolver.SPSOLVE
    #  Only consulted for GMRES_ILU.  Must be tighter than tol_residual, or the
    #  linear error pollutes the nonlinear iteration.
    linear_tol: float = 1.0e-10

    # ---- penalty ----------------------------------------------------------
    #  lambda = penalty_C * mu.  Scaling WITH viscosity keeps the
    #  penalty-to-viscous ratio constant across a Reynolds sweep; a fixed
    #  absolute lambda would let it drift.  [ZTN14 Eq. 4.32]
    penalty_C: float = 1.0e7

    # ---- output -----------------------------------------------------------
    outdir: str = "results"
    verbose: bool = True
    save_figures: bool = True
    export_data: bool = True

    # -- convenience ---------------------------------------------------------

    @property
    def is_fem(self):
        """True for the node-based finite element path."""
        return self.method is NumericalMethod.FEM

    @property
    def is_fvm(self):
        """True for the cell-centred finite volume path."""
        return self.method is NumericalMethod.FVM

    @property
    def is_steady(self):
        """True when no physical time derivative is integrated."""
        return self.time_scheme is TimeScheme.STEADY

    @property
    def is_les(self):
        """True when a scale-resolving (LES/DES) closure is selected."""
        return self.turbulence in SCALE_RESOLVING_MODELS

    @property
    def is_rans(self):
        """True when a Reynolds-averaged closure is selected."""
        return self.turbulence in RANS_MODELS

    @property
    def cell_shape(self):
        """``"quad"`` or ``"tri"`` -- the shape the mesh generator will produce."""
        return MESH_CELL_SHAPE[self.mesh_type]

    @property
    def carries_pressure(self):
        """True when pressure is an unknown rather than post-processed."""
        return self.formulation in PRESSURE_CARRYING_FORMULATIONS

    @property
    def n_turbulence_equations(self):
        """Number of turbulence transport equations solved (0 for algebraic)."""
        return TRANSPORT_TURBULENCE_MODELS.get(self.turbulence, 0)

    def to_dict(self):
        """Plain-dictionary form, for logging and for embedding in exports."""
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, Enum):
                d[k] = v.value
            elif isinstance(v, list):
                d[k] = [x.value if isinstance(x, Enum) else x for x in v]
        return d

    # -- serialisation -------------------------------------------------------
    #  A case that cannot be written down and read back is not reproducible, and
    #  "reproducible" here has to mean bit-identical: the round trip below is
    #  gated on equality of the reconstructed config, not on it merely loading.
    #  The failure this guards against is an enum whose value string differs from
    #  its member name, which is EVERY enum here (``ElementPair.P2_P1`` has value
    #  ``"P2/P1"``), so a naive round trip through ``asdict`` cannot be reversed
    #  by name lookup and would fail silently on the first field it guessed.

    @classmethod
    def from_dict(cls, d):
        """Rebuild a RunConfig from ``to_dict`` output.

        Unknown keys are an ERROR rather than being ignored.  A case file written
        by a later version, or with a typo in a field name, would otherwise load
        cleanly and run with defaults for exactly the settings the user had gone
        to the trouble of specifying.
        """
        types = {f: t for f, t in cls.__annotations__.items()}
        unknown = sorted(set(d) - set(types))
        if unknown:
            raise ConfigurationError([Issue(
                "error", "case/unknown-field",
                f"case data contains field(s) {unknown} that RunConfig does not "
                f"define. Ignoring them would run a DIFFERENT case from the one "
                f"described by the file, with defaults silently substituted for "
                f"the settings that were deliberately written down.",
                None)])

        #  One lookup table per enum, keyed by VALUE, because that is what
        #  to_dict emits and the values are not the member names.
        #
        #  DERIVED FROM THE ANNOTATIONS, not listed by hand.  A hand-written
        #  tuple here is a second place for the same truth, and it drifted
        #  immediately: adding ``viscous_operator`` to RunConfig left the enum
        #  off this list, so the field round-tripped as the bare STRING
        #  "laplacian" instead of the member -- which the case gate caught on
        #  three of its five configurations.  Anything typed as an Enum subclass
        #  is now picked up automatically.
        #
        #  ``PhysicsModule`` is added EXPLICITLY because it appears only inside
        #  ``List[PhysicsModule]``, so it is not among the annotation values and
        #  deriving alone would miss it -- which it did, with a KeyError on the
        #  first configuration carrying a physics module.  That is the honest cost
        #  of deriving: the container case still needs naming, and naming one
        #  thing is much less drift-prone than naming eleven.
        enums = {t: {m.value: m for m in t} for t in set(types.values())
                 if isinstance(t, type) and issubclass(t, Enum)}
        enums[PhysicsModule] = {m.value: m for m in PhysicsModule}

        kwargs = {}
        for name, raw in d.items():
            target = types[name]
            if target in enums:
                kwargs[name] = _member_from_value(enums[target], target, raw,
                                                  name)
            elif name == "physics":
                kwargs[name] = [
                    _member_from_value(enums[PhysicsModule], PhysicsModule, x,
                                       name) for x in raw]
            else:
                kwargs[name] = raw
        return cls(**kwargs)

    def to_json(self, path=None, indent=2):
        """Serialise to JSON.  Returns the text; writes it too when ``path`` is given."""
        import json
        text = json.dumps(self.to_dict(), indent=indent, sort_keys=True)
        if path is not None:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        return text

    @classmethod
    def from_json(cls, source):
        """Load from a JSON string or a path to a JSON file."""
        import json
        import os
        text = source
        if isinstance(source, str) and not source.lstrip().startswith("{") \
                and os.path.exists(source):
            with open(source, "r", encoding="utf-8") as fh:
                text = fh.read()
        return cls.from_dict(json.loads(text))


def _member_from_value(table, enum_cls, raw, field_name):
    """Resolve an enum member from its ``value``, naming the alternatives on failure.

    Listing the admissible values in the message is the difference between a user
    fixing a case file in one attempt and fixing it in five.
    """
    if isinstance(raw, enum_cls):
        return raw
    try:
        return table[raw]
    except KeyError:
        opts = ", ".join(sorted(table))
        raise ConfigurationError([Issue(
            "error", "case/bad-value",
            f"field '{field_name}' has value {raw!r}, which is not a member of "
            f"{enum_cls.__name__}. Admissible values: {opts}.",
            None)]) from None


# =============================================================================
#  SECTION 5 -- THE VALIDITY ORACLE
# =============================================================================
#  Each rule is a small function taking the configuration and returning a list of
#  Issues.  Keeping them separate means a rule can be read, cited and tested on
#  its own, and the reason for each rejection stays attached to the rule that
#  produced it.
# -----------------------------------------------------------------------------

def _rule_element_mesh_compatibility(cfg):
    """The element pair must match the cell shape the mesh generator produces."""
    issues = []
    shape = cfg.cell_shape
    is_tri_pair = cfg.element in TRIANGULAR_PAIRS
    if shape == "tri" and not is_tri_pair:
        issues.append(Issue(
            "error", "element/mesh",
            f"element pair {cfg.element.value} is defined on quadrilaterals, but "
            f"mesh type '{cfg.mesh_type.value}' produces triangles. Choose a "
            f"triangular pair (P1/P1, P2/P1, P1b/P1) or a quadrilateral mesh.",
            None))
    if shape == "quad" and is_tri_pair:
        issues.append(Issue(
            "error", "element/mesh",
            f"element pair {cfg.element.value} is defined on triangles, but mesh "
            f"type '{cfg.mesh_type.value}' produces quadrilaterals. Choose a "
            f"quadrilateral pair (Q1/Q0, Q1/Q1, Q2/Q1, Q2/P1dc) or a triangular "
            f"mesh.",
            None))
    return issues


def _rule_geometry_mesh_support(cfg):
    """The geometry must be representable by the requested mesh type."""
    issues = []
    supported = GEOMETRY_MESH_SUPPORT.get(cfg.geometry, set())
    if cfg.mesh_type not in supported:
        names = ", ".join(sorted(m.value for m in supported))
        extra = ""
        if cfg.geometry in CURVED_GEOMETRIES and \
                cfg.mesh_type is MeshType.STRUCTURED_QUAD:
            extra = (" A tensor-product structured quadrilateral mesh cannot "
                     "conform to a curved boundary without cut cells or a "
                     "curvilinear mapping, neither of which this solver "
                     "implements.")
        issues.append(Issue(
            "error", "geometry/mesh",
            f"geometry '{cfg.geometry.value}' cannot be meshed with "
            f"'{cfg.mesh_type.value}'. Supported: {names}.{extra}",
            "Shewchuk02" if extra else None))
    return issues


def _rule_penalty_needs_no_pressure_dofs(cfg):
    """The penalty formulation eliminates pressure, so pressure DOFs are wrong.

    This is the headline example of a self-contradictory request: the penalty
    method's entire purpose is to remove pressure as an unknown, whereas
    Taylor-Hood and friends exist to interpolate it well.
    """
    issues = []
    if cfg.formulation is not Formulation.PENALTY:
        return issues
    if cfg.element is not ElementPair.Q1_Q0 and \
            cfg.element not in {ElementPair.P1_P1, ElementPair.Q1_Q1}:
        issues.append(Issue(
            "error", "penalty/element",
            f"the PENALTY formulation eliminates pressure as an unknown "
            f"(p = -lambda*div(u), recovered in post-processing), so an "
            f"inf-sup-stable pressure interpolation such as {cfg.element.value} "
            f"has nothing to interpolate. Penalty is algebraically equivalent to "
            f"Q1/Q0. Either select formulation=MIXED (or SUPG_PSPG) to carry "
            f"pressure, or keep PENALTY with an equal-order/Q1-Q0 pair.",
            "ZTN14"))
    return issues


def _rule_penalty_needs_varying_gradients(cfg):
    """The penalty method LOCKS on linear triangles, and must be refused there.

    Selective reduced integration works by evaluating the penalty term at fewer
    points than the viscous term, which relaxes the incompressibility constraint
    from "everywhere in the element" to "at the sample points only".  That relies
    on the basis gradients VARYING within the element, so that fewer samples is
    genuinely a weaker constraint.

    On a P1 triangle the gradients are CONSTANT.  A one-point rule therefore
    integrates the penalty term EXACTLY -- it is full integration wearing the
    name of reduced integration, and no relaxation occurs.  The large penalty
    then over-constrains the element and drives the velocity toward the only
    exactly divergence-free field a linear triangle admits, which is a constant.
    This is volumetric LOCKING.

    Measured with the MMS harness: P1 + penalty gives a NEGATIVE convergence rate
    (L2 order -0.27), the error growing from 0.23 to 0.39 under refinement, and it
    worsens monotonically as the penalty constant is raised (0.157 at C = 1e2,
    0.284 at C = 1e7).  Q1 + penalty on the same study gives the textbook
    L2 = 2.00, H1 = 1.00.  The failure is the formulation, not the code.

    Remedies, in order of preference:
      * a quadrilateral mesh, where Q1 gradients vary bilinearly;
      * SUPG_PSPG on the triangles, which stabilises pressure instead of
        penalising divergence (verified: L2 = 1.95, H1 = 1.02);
      * an inf-sup-stable triangular pair such as P2/P1 or the MINI element.
    """
    issues = []
    if cfg.formulation is not Formulation.PENALTY:
        return issues
    if cfg.cell_shape == "tri":
        issues.append(Issue(
            "error", "penalty/locking",
            "the PENALTY formulation cannot be used on LINEAR TRIANGLES. P1 "
            "shape-function gradients are constant within an element, so the "
            "one-point 'reduced' rule integrates the penalty term exactly and no "
            "constraint relaxation occurs -- the element locks volumetrically and "
            "the solution converges to the wrong answer (verified by MMS: "
            "observed L2 order -0.27, i.e. the error GROWS under refinement). Use "
            "a quadrilateral mesh with Q1, or switch to formulation=SUPG_PSPG on "
            "triangles, or use an inf-sup-stable pair (P2/P1, P1b/P1) with "
            "formulation=MIXED.",
            "ReddyGartling10"))
    return issues


def _rule_inf_sup(cfg):
    """A mixed formulation demands an inf-sup-stable pair, or PSPG stabilisation.

    This encodes the single most important stability result in incompressible
    FEM.  An unstabilised equal-order pair does not merely lose accuracy: the
    pressure develops a chequerboard mode that carries no physical information.
    """
    issues = []
    if cfg.formulation is Formulation.MIXED:
        if cfg.element in EQUAL_ORDER_PAIRS:
            issues.append(Issue(
                "error", "inf-sup",
                f"element pair {cfg.element.value} is equal-order and does NOT "
                f"satisfy the inf-sup (LBB) condition, so an unstabilised MIXED "
                f"formulation admits spurious chequerboard pressure modes. Use a "
                f"stable pair (Q2/Q1, Q2/P1dc, P2/P1, P1b/P1) or switch to "
                f"formulation=SUPG_PSPG, whose PSPG term legitimises equal-order "
                f"interpolation.",
                "HughesFranca86"))
        elif cfg.element is ElementPair.Q1_Q0:
            issues.append(Issue(
                "warning", "inf-sup",
                "Q1/Q0 does not satisfy inf-sup. It is usable (and is what the "
                "penalty formulation reduces to), but the recovered pressure may "
                "carry chequerboard modes that nodal averaging smooths without "
                "removing. Velocity and integral quantities such as drag are "
                "largely unaffected; pointwise pressure is not trustworthy.",
                "GreshoSani00"))
    return issues


def _rule_stabilized_equal_order_is_fine(cfg):
    """Note when a stabilised formulation is paired with a stable element.

    Not an error -- merely wasteful, and worth saying so, because the cost of a
    higher-order pair is real and the pressure stabilisation makes it
    unnecessary.
    """
    issues = []
    if cfg.formulation in PRESSURE_STABILIZED_FORMULATIONS and \
            cfg.element in INF_SUP_STABLE_PAIRS:
        issues.append(Issue(
            "warning", "redundant-stabilisation",
            f"{cfg.formulation.value} already provides pressure stabilisation, so "
            f"the inf-sup-stable pair {cfg.element.value} is not required. This "
            f"is valid and slightly over-engineered: an equal-order pair "
            f"(Q1/Q1, P1/P1) would be cheaper at comparable accuracy.",
            "HughesFranca86"))
    return issues


def _rule_les_requires_unsteady(cfg):
    """LES/DES resolve time-dependent eddies; a steady LES is a category error."""
    issues = []
    if cfg.is_les and cfg.is_steady:
        issues.append(Issue(
            "error", "les/steady",
            f"turbulence model '{cfg.turbulence.value}' is scale-resolving: it "
            f"represents the large eddies EXPLICITLY in time and models only the "
            f"subgrid scales. A steady solve has no time-dependent content for it "
            f"to resolve, so the combination is not an approximation but a "
            f"contradiction. Select a transient scheme (BDF2 or "
            f"GENERALIZED_ALPHA), or use a RANS closure for a steady run.",
            "Sagaut06"))
    return issues


def _rule_les_in_2d(cfg):
    """Warn that a 2-D LES violates the cascade assumption of its own SGS model.

    This is the most important warning in the oracle, because the computation
    will converge and produce plausible pictures.  The failure is physical, not
    numerical, and therefore invisible in the output.
    """
    issues = []
    if cfg.is_les:
        issues.append(Issue(
            "warning", "les/2d",
            "this solver is two-dimensional. Three-dimensional turbulence "
            "cascades energy from large to small scales, and every subgrid-scale "
            "model assumes that forward cascade; two-dimensional turbulence has "
            "an INVERSE cascade (energy to large scales, enstrophy to small). A "
            "2-D LES is therefore not a coarse 3-D LES -- it applies the model "
            "against its own premise. The run is legitimate as a demonstration of "
            "the numerics and of how an SGS model is implemented, but its output "
            "must NOT be quoted as a turbulence prediction.",
            "Kraichnan67"))
    return issues


def _rule_streamwise_ends(cfg):
    """The end treatment must match what the geometry IS.

    Three distinct problems, in decreasing severity.

    (1) ERROR: stress-divergence with TRACTION_FREE ends.  The natural condition
        the weak form then imposes on the x-ends is
        mu(dv/dx + du/dy) = 0, i.e. ZERO WALL SHEAR -- the largest term in a
        channel.  MEASURED against the exact parabola: 6.5e-2 and NOT falling
        under refinement, against 2.8e-14 once the ends are identified.  This is
        not an accuracy penalty, it is the wrong problem, so it is an error.

    (2) WARNING: a fully-developed geometry with an inlet/outlet pair.  Legal, and
        it is what the channel gate did for the whole project, but it invents a
        boundary in the one direction where the physics has none.  Only a warning
        because with the Laplacian operator it happens to be harmless -- that
        form's natural condition is satisfied by the exact solution.  Luck rather
        than correctness, and worth saying so.

    (3) WARNING: PERIODIC on a geometry with an obstacle or a developing flow.
        The cylinder wake is not periodic in x; identifying the ends would wrap
        the wake onto the stagnation point.

    ``PLANE_CHANNEL`` is the only geometry in the registry that is genuinely
    fully-developed.  UNIT_SQUARE is a manufactured-solution domain with
    prescribed data everywhere and LID_CAVITY is enclosed, so neither has
    streamwise ends at all; both are exempt rather than silently warned about.
    """
    fully_developed = {Geometry.PLANE_CHANNEL}
    exempt = {Geometry.UNIT_SQUARE, Geometry.LID_CAVITY}
    issues = []

    if cfg.method is not NumericalMethod.FEM:
        return issues

    if cfg.streamwise_ends is StreamwiseEnds.TRACTION_FREE and \
            cfg.viscous_operator is ViscousOperator.STRESS_DIVERGENCE:
        issues.append(Issue(
            "error", "streamwise_ends/traction_free_stress_div",
            f"streamwise_ends=traction_free with "
            f"viscous_operator=stress_divergence. On a traction-free x-end the "
            f"stress-divergence weak form imposes mu(dv/dx + du/dy) = 0, which "
            f"for a channel means ZERO WALL SHEAR -- the largest term in the "
            f"flow. Measured on constant-viscosity Poiseuille against the exact "
            f"parabola: 6.5e-02 error, NOT converging under refinement, against "
            f"2.8e-14 with periodic ends. Use streamwise_ends=periodic, which is "
            f"what a fully-developed channel is.",
            "ZTN14"))

    if cfg.geometry in fully_developed and \
            cfg.streamwise_ends is StreamwiseEnds.INFLOW_OUTFLOW:
        issues.append(Issue(
            "warning", "streamwise_ends/invented_boundary",
            f"geometry={cfg.geometry.value} is fully developed -- the flow at "
            f"the outlet IS the flow at the inlet -- but streamwise_ends="
            f"inflow_outflow puts a boundary in the one direction where the "
            f"physics has none. This is legal and, with the Laplacian viscous "
            f"operator, harmless by luck: that form's natural condition "
            f"mu dv/dx = 0 happens to be satisfied by the exact solution. It is "
            f"not harmless in general. Prefer streamwise_ends=periodic.",
            "ZTN14"))

    if cfg.streamwise_ends is StreamwiseEnds.PERIODIC and \
            cfg.geometry not in fully_developed and cfg.geometry not in exempt:
        issues.append(Issue(
            "warning", "streamwise_ends/periodic_on_developing_flow",
            f"streamwise_ends=periodic on geometry={cfg.geometry.value}, which "
            f"is not a fully-developed flow. Identifying the x-ends wraps the "
            f"outlet onto the inlet, so a wake would be fed back onto the "
            f"upstream stagnation point. Periodicity is appropriate for the "
            f"plane channel and for a droplet train, not for flow past an "
            f"obstacle.",
            "ZTN14"))

    return issues


def _rule_viscous_operator_for_variable_mu(cfg):
    """A spatially varying viscosity REQUIRES the stress-divergence operator.

    The two forms differ by INT mu grad w : grad u^T, which vanishes only for
    constant mu.  This rule is an ERROR rather than a warning because the failure
    is not a loss of accuracy -- the Laplacian form is a consistent
    discretisation of a DIFFERENT equation, so refining the mesh converges to the
    wrong answer.

    MEASURED, on a manufactured solution with mu(y) = 1 + 60 exp(y), P2 elements,
    Stokes limit (``femlib.verification.operators``):

        stress-divergence, physical source   L2 order  3.04
        Laplacian,         physical source   L2 order -0.04, and the finest
                                             error is 1.056x the coarsest

    A flat or growing error under refinement is the signature of an inconsistent
    operator rather than an under-resolved one, and it is what makes this an error
    and not a preference.

    WHAT COUNTS AS VARIABLE mu here: any turbulence closure (the eddy viscosity
    is the whole point), and level-set or VOF multiphase (mu jumps across the
    interface).  Porous and MHD do not vary mu itself, so they are not listed.

    FVM IS EXEMPT.  Its diffusion flux is built from the face-normal gradient
    with an explicit non-orthogonal correction, so this particular decomposition
    does not arise -- and ``viscous_operator`` is reported as not applicable
    there by the method-scope machinery rather than by this rule.
    """
    if cfg.method is not NumericalMethod.FEM:
        return []
    if cfg.viscous_operator is ViscousOperator.STRESS_DIVERGENCE:
        return []

    reasons = []
    if cfg.turbulence is not TurbulenceModel.NONE:
        reasons.append(f"turbulence={cfg.turbulence.value} makes mu_eff = "
                       f"mu + mu_t vary across the domain (nu_t/nu reaches ~60 "
                       f"on a wall-resolved channel, varying as kappa*y over the "
                       f"first few elements)")
    interface = [p for p in cfg.physics
                 if p in (PhysicsModule.LEVEL_SET, PhysicsModule.VOF)]
    if interface:
        reasons.append(f"physics={interface[0].value} makes mu jump across the "
                       f"interface, by a factor of 100 in the Hysing benchmark")
    if not reasons:
        return []

    return [Issue(
        "error", "viscous_operator/variable_mu",
        f"viscous_operator=laplacian with a SPATIALLY VARYING viscosity: "
        f"{'; and '.join(reasons)}. The Laplacian form INT mu grad w : grad u "
        f"drops the transpose part of the strain rate, and those terms integrate "
        f"to zero ONLY for constant mu -- so this is not a less accurate "
        f"discretisation of the right equation, it is a consistent "
        f"discretisation of the wrong one. Measured on a manufactured solution "
        f"with mu varying by 2.7x: stress-divergence converges at L2 order 3.04, "
        f"the Laplacian form at -0.04 with the error NOT falling under a 4x "
        f"refinement. Set viscous_operator=stress_divergence.",
        "GreshoSani00")]


def _rule_turbulence_regime(cfg):
    """Warn when a turbulence model is used in a laminar regime, or omitted in a
    turbulent one.  Both directions are mistakes worth catching."""
    issues = []
    if cfg.turbulence is not TurbulenceModel.NONE and \
            cfg.reynolds < LAMINAR_RE_CEILING:
        issues.append(Issue(
            "warning", "turbulence/regime",
            f"Re = {cfg.reynolds:g} is below the laminar ceiling "
            f"({LAMINAR_RE_CEILING:g}) for this class of geometry, so the flow "
            f"is expected to be laminar. A turbulence model will add eddy "
            f"viscosity to a flow that has none, over-predicting diffusion and "
            f"suppressing genuine unsteadiness. Use turbulence=NONE below "
            f"Re ~ 1000 unless you are deliberately testing the model itself.",
            "Pope00"))
    if cfg.turbulence is TurbulenceModel.NONE and cfg.reynolds > 5000.0:
        issues.append(Issue(
            "warning", "turbulence/regime",
            f"Re = {cfg.reynolds:g} is well into the turbulent regime but no "
            f"turbulence model is selected. A laminar computation at this "
            f"Reynolds number is a direct numerical simulation, which on an "
            f"affordable 2-D mesh will be under-resolved rather than laminar: "
            f"the result will depend on the mesh instead of converging.",
            "Pope00"))
    return issues


def _rule_wall_functions_and_kepsilon(cfg):
    """k-epsilon is inaccurate in the near-wall region and needs wall functions.

    Included because the failure is specific and instructive: the model's own
    dissipation equation misbehaves as the wall is approached, which is exactly
    the deficiency k-omega was introduced to repair.
    """
    issues = []
    if cfg.turbulence is TurbulenceModel.K_EPSILON:
        issues.append(Issue(
            "warning", "k-epsilon/wall",
            "the standard k-epsilon model is known to be inaccurate in the "
            "viscous near-wall region and is normally used with wall functions "
            "rather than integrated to the wall. This is precisely the defect "
            "that motivated k-omega and, later, k-omega SST. It is included here "
            "for that pedagogical contrast; prefer K_OMEGA_SST for a "
            "wall-resolved computation.",
            "Menter94"))
    return issues


def _rule_multiphase_requires_unsteady(cfg):
    """Interface transport is an evolution equation; steady multiphase is wrong."""
    issues = []
    unsteady_requested = [pm for pm in cfg.physics
                          if pm in INTRINSICALLY_UNSTEADY_PHYSICS]
    if unsteady_requested and cfg.is_steady:
        names = ", ".join(pm.value for pm in unsteady_requested)
        issues.append(Issue(
            "error", "multiphase/steady",
            f"physics module(s) [{names}] transport a field in time -- an "
            f"interface position or a particle trajectory -- so they are "
            f"intrinsically unsteady and cannot be posed as a steady problem. "
            f"Select a transient time scheme.",
            "Hysing09"))
    return issues


def _rule_one_interface_method(cfg):
    """Level-set and VOF are alternative representations of the same interface."""
    issues = []
    if PhysicsModule.LEVEL_SET in cfg.physics and PhysicsModule.VOF in cfg.physics:
        issues.append(Issue(
            "error", "multiphase/duplicate",
            "LEVEL_SET and VOF are two different representations of the SAME "
            "interface (a smooth signed-distance function versus a volume "
            "fraction). Enabling both would advect two independent, mutually "
            "inconsistent interfaces. Choose one: level-set gives smooth "
            "curvature and hence better surface tension; VOF conserves mass by "
            "construction.",
            "Olsson05"))
    return issues


def _rule_one_way_coupling_validity(cfg):
    """ONE_WAY coupling is only correct for physics that do not affect momentum."""
    issues = []
    if cfg.coupling is not CouplingStrategy.ONE_WAY:
        return issues
    offenders = [pm for pm in cfg.physics if pm in MOMENTUM_COUPLED_PHYSICS]
    if offenders:
        names = ", ".join(pm.value for pm in offenders)
        issues.append(Issue(
            "error", "coupling/one-way",
            f"ONE_WAY coupling solves the flow first and then the auxiliary "
            f"fields on a frozen velocity. Module(s) [{names}] feed BACK into the "
            f"momentum equation (through density and surface tension, a Darcy "
            f"sink, the Lorentz force, or boundary motion), so freezing the flow "
            f"discards the coupling that defines the problem. Use SEGREGATED or "
            f"MONOLITHIC.",
            None))
    return issues


def _rule_boussinesq_note(cfg):
    """Heat transfer may be one-way (passive) or two-way (buoyant); say which."""
    issues = []
    if PhysicsModule.HEAT in cfg.physics and \
            cfg.coupling is CouplingStrategy.ONE_WAY:
        issues.append(Issue(
            "warning", "heat/coupling",
            "HEAT with ONE_WAY coupling treats temperature as a passive scalar: "
            "the flow transports heat but buoyancy does not act back on the "
            "flow. That is correct for forced convection with small temperature "
            "differences, and wrong for natural or mixed convection. If buoyancy "
            "matters, use SEGREGATED so the Boussinesq body force is applied.",
            "Incropera11"))
    return issues


def _rule_compressible_formulation(cfg):
    """Artificial compressibility is a formulation, not a physics module."""
    issues = []
    if cfg.formulation is Formulation.ARTIFICIAL_COMPRESSIBILITY:
        if cfg.is_steady:
            issues.append(Issue(
                "warning", "compressible/steady",
                "ARTIFICIAL_COMPRESSIBILITY relaxes the divergence constraint "
                "with an artificial equation of state and marches pressure in "
                "pseudo-time. Used with a steady solve it behaves as a "
                "constraint-relaxation device rather than a compressible model. "
                "That is a legitimate way to reach a steady incompressible "
                "answer; it is not a compressible-flow computation.",
                "Chorin67"))
        if cfg.element in EQUAL_ORDER_PAIRS:
            issues.append(Issue(
                "error", "compressible/element",
                "ARTIFICIAL_COMPRESSIBILITY on an EQUAL-ORDER pair produces a "
                "nonsingular system with a non-convergent pressure. The "
                "M_p/(beta dt) block fills the zero pressure-pressure block, so "
                "the solve succeeds where MIXED is exactly singular -- but it is "
                "not a consistent stabilisation, and the inf-sup violation "
                "remains. Measured on Taylor-Green, P1/P1: the pressure error was "
                "1.26e+06, 14.8, 14.4 at h = 0.12, 0.06, 0.03, i.e. it STALLS "
                "under refinement while the velocity error converges normally. "
                "SUPG_PSPG on the same pair gives 1.7e-01. Use SUPG_PSPG for "
                "equal-order interpolation, or an LBB-stable pair here.",
                "Chorin67"))
    return issues


def _rule_projection_element(cfg):
    """A projection method needs a pressure space, and prefers a stable pair."""
    issues = []
    if cfg.formulation is Formulation.PROJECTION:
        if cfg.element is ElementPair.Q1_Q0:
            issues.append(Issue(
                "error", "projection/element",
                "the PROJECTION (fractional-step) method solves a pressure "
                "Poisson equation, which requires a genuine pressure "
                "interpolation. Q1/Q0 provides only element-wise constants, "
                "giving no continuous pressure space for the Poisson solve. Use "
                "Q1/Q1, Q2/Q1, P1/P1 or P2/P1.",
                "Chorin68"))
    return issues


def _rule_linear_solver_tolerance(cfg):
    """An iterative linear tolerance must be tighter than the nonlinear one."""
    issues = []
    if cfg.linear_solver is LinearSolver.GMRES_ILU:
        if cfg.linear_tol >= cfg.tol_residual:
            issues.append(Issue(
                "error", "linear/tolerance",
                f"linear_tol = {cfg.linear_tol:g} is not tighter than "
                f"tol_residual = {cfg.tol_residual:g}. If the linear solve is no "
                f"more accurate than the nonlinear convergence bar, the outer "
                f"iteration stalls on linear-solver error and the reported "
                f"residual measures the preconditioner rather than the physics. "
                f"Use linear_tol <= 0.01 * tol_residual.",
                "Saad03"))
        issues.append(Issue(
            "warning", "linear/iterative",
            "GMRES+ILU is selected instead of the direct sparse solve. This "
            "departs from the strict course constraint (spsolve only) and "
            "introduces a solver tolerance as an extra error source, but it is "
            "the practical choice for long transient runs where repeated LU "
            "factorisation dominates the cost.",
            "Saad03"))
    return issues


def _rule_transient_parameters(cfg):
    """Elementary sanity of the time-stepping parameters."""
    issues = []
    if not cfg.is_steady:
        if cfg.dt <= 0.0:
            issues.append(Issue(
                "error", "time/dt",
                f"dt = {cfg.dt:g} must be strictly positive for a transient run.",
                None))
        if cfg.t_end <= cfg.dt:
            issues.append(Issue(
                "error", "time/t_end",
                f"t_end = {cfg.t_end:g} must exceed dt = {cfg.dt:g}; otherwise "
                f"the run does not complete a single step.",
                None))
        nsteps = int(cfg.t_end / cfg.dt) if cfg.dt > 0 else 0
        if nsteps > 20000:
            issues.append(Issue(
                "warning", "time/cost",
                f"the requested run is {nsteps} time steps. With Picard "
                f"sub-iterations this is of order {nsteps * 4} linear solves; "
                f"with a direct solver that is likely hours. Consider "
                f"linear_solver=GMRES_ILU, a larger dt, or a shorter t_end.",
                None))
    if cfg.time_scheme is TimeScheme.CRANK_NICOLSON and cfg.is_les:
        issues.append(Issue(
            "warning", "time/les-scheme",
            "Crank-Nicolson is non-dissipative, so it does not damp the "
            "highest resolved wavenumbers, where an LES computation is least "
            "reliable. GENERALIZED_ALPHA is preferred for LES because it damps "
            "the unresolved scales while leaving the resolved ones alone.",
            "Jansen00"))
    return issues


def _rule_penalty_range(cfg):
    """The penalty constant must sit in the well-conditioned band."""
    issues = []
    if cfg.formulation is Formulation.PENALTY:
        if not (1.0e4 <= cfg.penalty_C <= 1.0e12):
            issues.append(Issue(
                "error", "penalty/range",
                f"penalty_C = {cfg.penalty_C:g} is outside the usable range "
                f"[1e4, 1e12]. Too small and incompressibility is not enforced; "
                f"too large and the penalty term swamps the viscous term in "
                f"floating point, losing the physics to round-off.",
                "ReddyGartling10"))
        elif not (1.0e7 <= cfg.penalty_C <= 1.0e8):
            issues.append(Issue(
                "warning", "penalty/range",
                f"penalty_C = {cfg.penalty_C:g} lies outside the recommended "
                f"band [1e7, 1e8]. The wider range [1e4, 1e12] is usable, but "
                f"check the mass-conservation diagnostic: the discrete "
                f"divergence scales as 1/lambda.",
                "ZTN14"))
    return issues


def _rule_relaxation_range(cfg):
    """Under-relaxation must lie in (0, 1]."""
    issues = []
    if not (0.0 < cfg.omega0 <= 1.0):
        issues.append(Issue(
            "error", "relaxation/range",
            f"omega0 = {cfg.omega0:g} must lie in (0, 1]. Zero would freeze the "
            f"iteration; above one is over-relaxation, which is not supported "
            f"here because it easily destabilises the Picard map.",
            None))
    return issues


def _rule_mms_geometry(cfg):
    """MMS wants a geometry that contributes nothing but the discretisation."""
    issues = []
    if cfg.geometry is Geometry.UNIT_SQUARE and cfg.turbulence is not \
            TurbulenceModel.NONE:
        issues.append(Issue(
            "warning", "mms/turbulence",
            "the unit square is the manufactured-solution domain, used to measure "
            "the observed order of accuracy of the discretisation. Combining it "
            "with a turbulence model is valid only if the manufactured solution "
            "also satisfies the model's transport equations, which requires "
            "manufacturing those fields too. Otherwise the measured order "
            "reflects an inconsistent source term rather than the scheme.",
            "Roache02"))
    return issues


def _rule_curved_boundary_element_order(cfg):
    """On a curved boundary, element order changes the GEOMETRY, not just accuracy.

    This is the reason the cylinder was chosen as the primary geometry, so the
    oracle states it explicitly rather than leaving the user to notice.
    """
    issues = []
    if cfg.geometry in CURVED_GEOMETRIES:
        first_order = cfg.element in {ElementPair.Q1_Q0, ElementPair.Q1_Q1,
                                      ElementPair.P1_P1, ElementPair.P1B_P1}
        if first_order:
            issues.append(Issue(
                "warning", "geometry/element-order",
                f"geometry '{cfg.geometry.value}' has a CURVED boundary, and "
                f"{cfg.element.value} uses straight-sided elements, so the "
                f"boundary is represented as a polygon. The geometric error is "
                f"O(h^2) and adds to the discretisation error -- it is a real "
                f"contribution to the drag coefficient, not a plotting artifact. "
                f"A quadratic pair (Q2/Q1, P2/P1) curves the boundary. Comparing "
                f"the two is an instructive exercise in its own right.",
                "SchaferTurek96"))
    return issues


# =============================================================================
#  PHASE-6 RULES -- EACH ENCODES A MEASUREMENT, NOT AN OPINION
# =============================================================================
#  Every threshold below was measured during Phase 6 and the number is quoted in
#  the message, so a user who doubts a rule can go and check it.  A rule that
#  cannot cite a measurement or a theorem does not belong in the oracle -- it is
#  a preference, and preferences that refuse configurations are just obstacles.
# -----------------------------------------------------------------------------

def _rule_fsi_requires_unsteady(cfg):
    """A structure with mass and stiffness has an equation of MOTION."""
    issues = []
    if PhysicsModule.FSI in cfg.physics and cfg.is_steady:
        issues.append(Issue(
            "error", "fsi/steady",
            "FSI integrates m s'' + c s' + k s = F, an equation of motion. A "
            "steady FSI problem is a category error in the same way a steady "
            "level-set is: the quantity of interest (an oscillation amplitude) "
            "does not exist in a steady solution. Select a transient scheme.",
            "Williamson04"))
    return issues


def _rule_fsi_added_mass(cfg):
    """Loose coupling is UNCONDITIONALLY unstable below a critical mass ratio.

    The threshold is not a rule of thumb: for a circular cylinder the added mass
    equals the displaced mass, so the per-step amplification of a loosely-coupled
    scheme is exactly m_a/lhs, and it exceeds 1 for m* < 1.  Measured against
    that closed form to 2.2e-16, with the threshold bracketed at m* = 1.01
    (decays 0.990) and m* = 0.99 (grows 1.010).  [Causin05]
    """
    issues = []
    if PhysicsModule.FSI not in cfg.physics:
        return issues
    m_star = cfg.mass_ratio
    loose = cfg.fsi_coupling == "explicit"
    if loose and m_star < 1.0:
        issues.append(Issue(
            "error", "fsi/added-mass",
            f"mass ratio m* = {m_star:g} < 1 with EXPLICIT (loose) coupling. "
            f"Below m* = 1 a loosely-coupled partitioned scheme is "
            f"UNCONDITIONALLY unstable -- the per-step amplification is m_a/m "
            f"= {1.0 / m_star:.3g} > 1 and NO admissible time step rescues it, "
            f"because the stabilising term is O(dt^2) while the amplification "
            f"is O(1). Use strong coupling with Aitken relaxation, which "
            f"converged in 3 iterations at every mass ratio down to m* = 0.1.",
            "Causin05"))
    elif loose:
        issues.append(Issue(
            "warning", "fsi/coupling-accuracy",
            "EXPLICIT (loose) coupling is STABLE at this mass ratio but not "
            "accurate: measured at m* = 10, lock-in amplitude A/D came out "
            "5.35% LOW against strong coupling while the frequency was right "
            "to 0.02%. The one-step lag acts as an artificial energy sink and "
            "lands on the amplitude -- the quantity a VIV response curve is "
            "made of. It is 4.7x cheaper; use it for a survey, not for a "
            "reported amplitude.",
            "Kuttler08"))
    return issues


def _rule_limit_cycle_needs_low_dissipation(cfg):
    """Backward Euler damps the very oscillation an unsteady run exists to find.

    BE's amplitude decay is -2 pi^2 / N per oscillation period at N steps per
    period.  At N = 60 that is -0.327, against a physical growth rate of about
    +0.33 for the Re = 100 cylinder wake -- near-exact cancellation.  BDF2 damps
    186x less at the same cost per step.
    """
    issues = []
    if cfg.is_steady or cfg.time_scheme is not TimeScheme.BACKWARD_EULER:
        return issues
    seeks_oscillation = (
        PhysicsModule.FSI in cfg.physics
        or cfg.geometry in CURVED_GEOMETRIES
        or cfg.reynolds >= 47.0)
    if seeks_oscillation:
        issues.append(Issue(
            "warning", "time-scheme/dissipation",
            "BACKWARD_EULER is first order and strongly damping: its amplitude "
            "decay is -2*pi^2/N per oscillation period (-0.327 at N = 60 steps "
            "per period). For the Re = 100 cylinder wake, whose instability "
            "grows at about +0.33 per period, that very nearly CANCELS the "
            "physics and the computation converges to a steady wake that does "
            "not shed -- a plausible and wrong answer. BDF2 damps 186x less at "
            "the same cost. Use BE only when a monotone approach to a steady "
            "state is what is wanted.",
            "Gresho90"))
    return issues


def _rule_mhd_quasi_static(cfg):
    """The implemented Lorentz coupling assumes the field is NOT distorted."""
    issues = []
    if PhysicsModule.MHD not in cfg.physics:
        return issues
    rm = cfg.magnetic_reynolds
    if rm > 1.0:
        issues.append(Issue(
            "error", "mhd/quasi-static",
            f"magnetic Reynolds number Rm = {rm:g} > 1. The implemented model "
            f"is QUASI-STATIC: it treats B as imposed and computes J = sigma "
            f"(u x B), which is valid only when the induced field is a small "
            f"correction (Rm << 1, typical of liquid metals in laboratory "
            f"ducts). At Rm ~ 1 the field is advected by the flow and an "
            f"induction equation must be solved -- that is not implemented.",
            "Davidson01"))
    elif rm > 0.1:
        issues.append(Issue(
            "warning", "mhd/quasi-static",
            f"Rm = {rm:g} is approaching the limit of the quasi-static "
            f"approximation (Rm << 1). Field distortion is being neglected.",
            "Davidson01"))
    return issues


def _rule_adjoint_consistency(cfg):
    """A discrete adjoint must transpose the SAME operator the state solved."""
    issues = []
    if PhysicsModule.ADJOINT not in cfg.physics:
        return issues
    if cfg.formulation in (Formulation.SUPG_PSPG, Formulation.GLS,
                           Formulation.VMS) and cfg.tau_scale > 0.0:
        issues.append(Issue(
            "warning", "adjoint/inconsistent",
            f"the adjoint is built by transposing the Newton Jacobian, which "
            f"OMITS the derivative of the SUPG term (that term is quadratic in "
            f"u). With tau_scale = {cfg.tau_scale:g} the discrete adjoint is "
            f"therefore inconsistent with the discrete state, and the duality "
            f"relation holds only approximately -- the gradient will not pass a "
            f"finite-difference check to the accuracy it otherwise would. The "
            f"adjoint gate runs at tau_scale = 0 for this reason.",
            "Giles00"))
    return issues


def _rule_shedding_resolution(cfg):
    """A mesh too coarse to sustain the wake instability reports a NULL result.

    Measured on the Schafer-Turek cylinder at Re = 100: h = 0.04 decays at ratio
    0.84 per shedding period and never sheds, while h = 0.03 saturates into a
    clean limit cycle.  The failure is silent -- a steady wake, no warning.
    """
    issues = []
    if cfg.geometry is not Geometry.CYLINDER_CHANNEL or cfg.is_steady:
        return issues
    re = cfg.reynolds
    h = cfg.mesh_size
    if re >= 47.0 and h > 0.03:
        issues.append(Issue(
            "warning", "mesh/shedding-resolution",
            f"mesh_size = {h:g} on the cylinder at Re = {re:g}. Measured on this "
            f"geometry, h = 0.04 CANNOT sustain the wake instability (the lift "
            f"envelope decays at ratio 0.84 per period) while h = 0.03 shed "
            f"cleanly. A mesh below the threshold produces a STEADY wake with "
            f"no error and no warning from the solver itself, which is "
            f"indistinguishable from 'the flow is steady'. Refine to h <= 0.03 "
            f"before concluding anything about shedding.",
            "SchaferTurek96"))
    return issues


def _rule_time_scheme_implemented(cfg):
    """An enum member is not an implementation, and the gap is invisible.

    ``TimeScheme`` documents five members; ``solver.transient_momentum_step``
    implements three (plus STEADY).  That gap already cost real time on this
    project: the enum described BDF2 as "the default unsteady choice" while only
    backward Euler existed, and the discrepancy was found by reading the solver,
    not by any error.  A configuration naming an unimplemented scheme should be
    refused here, where the reason can be stated, rather than deep in a solve.

    THIS RULE NOW DELEGATES, and the delegation is the point.  The hand-written
    set that used to live here covered ONE enum, and the same gap was meanwhile
    open in four turbulence models and in the Q2/P1dc pressure space -- neither
    of which any rule checked.  ``femlib.capabilities`` holds the classification
    for every enum, with a coverage gate that refuses an unclassified member, so
    the list cannot fall behind the code the way this set did.  The rule is kept
    under its own name because ``--explain time-scheme`` finds rules by name and
    docstring, and losing that topic to a refactor would be a regression in the
    explanation, not in the check.
    """
    return _capability_issues(cfg, cfg.time_scheme, "time-scheme")


#  ---------------------------------------------------------------------------
#  The generic availability rules.  These ask a different question from every
#  other rule in this module: not "is this combination admissible?" but "does a
#  solver for it exist?".  Both failures produce numbers with no meaning, and
#  only the first was ever checked -- MEASURED: validate() accepted
#  MIXED + Q2/P1dc without a single issue, and that pair has no pressure space.
#  ---------------------------------------------------------------------------

def _is_default(field_name, value):
    """True when ``value`` is what RunConfig would have used anyway.

    Needed to keep the not-applicable warning from firing on a field the user
    never touched: ``fvm_coupling`` has to have SOME value on a FEM run, and
    warning that an untouched default is ignored is noise, which trains a reader
    to skip the report the informative warnings also live in.
    """
    for f in dc_fields(RunConfig):
        if f.name == field_name:
            return value == f.default
    return False


def _capability_issues(cfg, member, rule_prefix, field_name=None, citation=None):
    """Shared body: refuse a selection with no implementation under cfg.method.

    Three outcomes, deliberately distinguished, because they demand different
    things of the user:

      NOT APPLICABLE  the option belongs to the OTHER method (an element pair
                      under FVM).  A warning, not an error -- an irrelevant field
                      should not block a valid run -- and reported only when the
                      value DIFFERS FROM THE DEFAULT, because a setting the user
                      deliberately chose and the solver silently ignores is how
                      one comes to believe a variant was tested, whereas an
                      untouched default carries no such implication.
      UNIMPLEMENTED   admissible, specified, no solver.  An ERROR: the run would
                      fall through to whatever the code does by default, which is
                      the failure mode BDF2 had.
      AVAILABLE       nothing to report.
    """
    from . import capabilities as cap          # imported late: cap imports us

    if not cap.is_applicable(member, cfg.method):
        if field_name is not None and _is_default(field_name, member):
            return []
        owner = cap.METHOD_SPECIFIC[type(member)]
        return [Issue(
            "warning", f"{rule_prefix}/not-applicable",
            f"'{member.value}' is a {owner.value.upper()}-only concept, and "
            f"method = {cfg.method.value}. The setting is IGNORED rather than "
            f"honoured, so this run does NOT test it. Either switch method, or "
            f"leave the field at its default to silence this.",
            None)]

    if cap.is_implemented(member, cfg.method):
        return []

    entry = cap.capability(member)
    elsewhere = sorted(m.value for m in (entry.methods if entry else ()))
    where = (f" It IS implemented for: {', '.join(elsewhere)}."
             if elsewhere else "")
    return [Issue(
        "error", f"{rule_prefix}/unimplemented",
        f"'{member.value}' is declared in {type(member).__name__} but no solver "
        f"exists for method = {cfg.method.value}.{where} "
        f"OBSTACLE: {cap.unimplemented_reason(member, cfg.method)}",
        (entry.citation if entry else None) or citation)]


def _rule_method_capabilities(cfg):
    """Every selected option must have an implementation for the chosen method.

    One rule covering every enum, because the alternative -- one rule per enum --
    is what left four turbulence models, two formulations, one mesh generator, one
    coupling strategy and the Q2/P1dc pressure space unchecked while a
    hand-written rule guarded ``TimeScheme`` alone.

    ``time_scheme`` is handled by its own rule so that ``--explain time-scheme``
    keeps working, and is skipped here to avoid reporting the same problem twice.
    """
    issues = []
    for field_name in ("method", "formulation", "element", "fvm_coupling",
                       "mesh_type", "geometry", "turbulence", "coupling",
                       "linear_solver"):
        member = getattr(cfg, field_name)
        issues.extend(_capability_issues(
            cfg, member, _RULE_PREFIX[type(member)], field_name))
    #  Physics is a LIST, so there is no single default to compare against and
    #  every entry was chosen deliberately by definition -- an empty list is the
    #  default, so anything present is a deliberate selection.
    for pm in cfg.physics:
        issues.extend(_capability_issues(cfg, pm, "physics"))
    return issues


#  Rule-id prefixes, so a message reads 'element/unimplemented' rather than
#  'ElementPair/unimplemented' -- the hyphenated form is what --explain matches
#  and what the user last saw in a report.
_RULE_PREFIX = {
    NumericalMethod: "method",
    Formulation: "formulation",
    ElementPair: "element",
    FvmCoupling: "fvm-coupling",
    MeshType: "mesh",
    Geometry: "geometry",
    TurbulenceModel: "turbulence",
    CouplingStrategy: "coupling",
    LinearSolver: "linear-solver",
    PhysicsModule: "physics",
    TimeScheme: "time-scheme",
}


def _rule_fvm_scope(cfg):
    """State plainly what the finite volume path is, and is not, verified for.

    The FVM path is gated on TWO cases and no more: steady laminar Poiseuille
    (``fvm.core.verify_poiseuille``) and the unsteady Taylor-Green vortex
    (``fvm.transient.verify_transient``), both on simple domains.  It shares mesh
    generation with the FEM path, so it will happily build the cylinder and run on
    it -- and there is no reference comparison behind that number.  The
    distinction between "runs" and "verified" is exactly the one this project
    keeps insisting on, so it is stated at configuration time rather than left to
    a reader of the gate registry.
    """
    issues = []
    if not cfg.is_fvm:
        return issues
    gated = {Geometry.PLANE_CHANNEL, Geometry.UNIT_SQUARE}
    if cfg.geometry not in gated:
        issues.append(Issue(
            "warning", "fvm/unverified-geometry",
            f"the FVM path is gated on the plane channel (steady Poiseuille) "
            f"and the unit square (unsteady Taylor-Green) only. Geometry "
            f"'{cfg.geometry.value}' will mesh and run -- fvm.mesh.build wraps "
            f"the same generator the FEM path uses -- but no reference "
            f"comparison exists for it on this path. Cross-check against the "
            f"FEM result before quoting a number.",
            "FerzigerPeric02"))
    if not cfg.is_steady:
        issues.append(Issue(
            "warning", "fvm/transient-order",
            f"the FVM transient path is MEASURED at temporal order 1.99 for the "
            f"time discretisation in isolation and about 0.87 for the fully "
            f"coupled system, where the pressure-velocity splitting is the "
            f"limiting term -- backward Euler and BDF2 come within 30% of each "
            f"other there. Choose BDF2 for the smaller error, but do not quote "
            f"second-order temporal accuracy for a coupled FVM result.",
            "Issa86"))
    return issues


def _rule_fvm_convection_scheme(cfg):
    """A first-order upwind FVM result is not a converged result, only a stable one.

    Recorded here because the deferred-correction limiter in ``fvm.core`` is
    second-order where the solution is smooth and reverts to first order at an
    extremum, which is the property that makes it bounded -- and also the property
    that makes an order-of-accuracy study on a flow with sharp features report
    something between 1 and 2 without either being wrong.  [VanLeer74] [Sweby84]
    """
    issues = []
    if cfg.is_fvm and cfg.reynolds > 1000.0 and cfg.turbulence is \
            TurbulenceModel.NONE:
        issues.append(Issue(
            "warning", "fvm/laminar-at-high-re",
            f"Re = {cfg.reynolds:g} with no turbulence model on the FVM path. "
            f"The FVM path has NO eddy-viscosity coupling at all "
            f"(fvm.core.simple takes a scalar mu), so this is the only choice "
            f"available there rather than a considered one -- the result is a "
            f"laminar solution of a turbulent problem.",
            "FerzigerPeric02"))
    return issues


def _rule_galpha_damping(cfg):
    """rho_inf is a spectral radius, and its two ends mean opposite things.

    Measured on the scalar test: the infinite-frequency amplification equals
    rho_inf exactly (0.50000 at rho_inf = 0.5, 1.00000 at rho_inf = 1), so the
    dial does precisely what it claims.  The warnings below are about whether
    the chosen value suits the RUN, not about whether the scheme works.
    """
    issues = []
    if cfg.time_scheme is not TimeScheme.GENERALIZED_ALPHA:
        return issues
    r = cfg.rho_inf
    if r < 0.0 or r > 1.0:
        issues.append(Issue(
            "error", "galpha/rho-inf-range",
            f"rho_inf = {r:g} is outside [0, 1]. It is the spectral radius at "
            f"infinite frequency, so a value above 1 amplifies the modes the "
            f"scheme exists to damp and the integration is unstable by "
            f"construction.",
            "ChungHulbert93"))
        return issues
    if r >= 0.999 and cfg.is_les:
        issues.append(Issue(
            "warning", "galpha/no-damping",
            f"rho_inf = {r:g} is the energy-conserving limit: unresolved "
            f"high-frequency content is NOT damped at all. For LES that is "
            f"usually wrong -- the scales the mesh cannot represent alias back "
            f"into the resolved range and pollute the spectrum the computation "
            f"exists to produce. rho_inf ~ 0.5 is the common choice.",
            "Jansen00"))
    if r <= 0.001:
        issues.append(Issue(
            "warning", "galpha/annihilation",
            f"rho_inf = {r:g} is asymptotic annihilation: infinite-frequency "
            f"content is removed in a single step. That is the most robust "
            f"setting and the most dissipative -- if the quantity of interest "
            f"is an oscillation amplitude, check it against a larger rho_inf "
            f"before quoting it.",
            "ChungHulbert93"))
    return issues


#  The rule registry.  Order matters only for the readability of the report.
_RULES = (
    _rule_element_mesh_compatibility,
    _rule_geometry_mesh_support,
    _rule_penalty_needs_no_pressure_dofs,
    _rule_penalty_needs_varying_gradients,
    _rule_inf_sup,
    _rule_stabilized_equal_order_is_fine,
    _rule_les_requires_unsteady,
    _rule_les_in_2d,
    _rule_turbulence_regime,
    _rule_viscous_operator_for_variable_mu,
    _rule_streamwise_ends,
    _rule_wall_functions_and_kepsilon,
    _rule_multiphase_requires_unsteady,
    _rule_one_interface_method,
    _rule_one_way_coupling_validity,
    _rule_boussinesq_note,
    _rule_compressible_formulation,
    _rule_projection_element,
    _rule_linear_solver_tolerance,
    _rule_transient_parameters,
    _rule_penalty_range,
    _rule_relaxation_range,
    _rule_mms_geometry,
    _rule_curved_boundary_element_order,
    #  Phase 6
    _rule_fsi_requires_unsteady,
    _rule_fsi_added_mass,
    _rule_limit_cycle_needs_low_dissipation,
    _rule_mhd_quasi_static,
    _rule_adjoint_consistency,
    _rule_time_scheme_implemented,
    _rule_galpha_damping,
    _rule_shedding_resolution,
    #  Availability, as distinct from admissibility.  See _rule_method_capabilities.
    _rule_method_capabilities,
    _rule_fvm_scope,
    _rule_fvm_convection_scheme,
)

#  Rules that reason about a FINITE ELEMENT notion -- the variational
#  formulation, the element pair, the penalty constant, the stabilisation scale.
#  Under FVM they have nothing to judge, and running them anyway makes the report
#  contradict itself: MEASURED on an FVM configuration, the oracle warned that
#  the element pair was "IGNORED rather than honoured" and then, two lines later,
#  advised choosing a cheaper element pair. Skipping them is not suppression --
#  _rule_method_capabilities still reports the inapplicable setting, once.
_FEM_ONLY_RULES = frozenset({
    _rule_element_mesh_compatibility,
    _rule_penalty_needs_no_pressure_dofs,
    _rule_penalty_needs_varying_gradients,
    _rule_inf_sup,
    _rule_stabilized_equal_order_is_fine,
    _rule_compressible_formulation,
    _rule_projection_element,
    _rule_penalty_range,
    _rule_curved_boundary_element_order,
    _rule_adjoint_consistency,
})


def validate(cfg, raise_on_error=True):
    """Run every rule against a configuration.

    Parameters
    ----------
    cfg : RunConfig
        The configuration to check.
    raise_on_error : bool
        If True (default) a ConfigurationError is raised when any rule reports an
        error.  Set False to obtain the issue list without raising -- used by the
        interactive front end, which wants to show problems and let the user
        correct them, and by the test suite.

    Returns
    -------
    list of Issue
        Every issue found, errors and warnings together.  An empty list means
        the configuration is valid and unremarkable.

    Design note: ALL rules are evaluated before anything is raised, so the user
    sees every problem at once instead of fixing them one run at a time.
    """
    issues = []
    for rule in _RULES:
        if cfg.is_fvm and rule in _FEM_ONLY_RULES:
            continue
        issues.extend(rule(cfg))
    if raise_on_error and any(i.severity == "error" for i in issues):
        raise ConfigurationError(issues)
    return issues


def report(cfg, issues=None):
    """Return a printable validation report for a configuration."""
    if issues is None:
        issues = validate(cfg, raise_on_error=False)
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]

    lines = ["=" * 78,
             "  CONFIGURATION VALIDATION",
             "=" * 78]
    lines.append(f"  method        : {cfg.method.value}")
    #  Only the settings the chosen method actually consumes are echoed.  Printing
    #  an element pair under FVM would present an ignored value as an honoured
    #  one, which is the same misreading _rule_method_capabilities warns about.
    if cfg.is_fem:
        lines.append(f"  formulation   : {cfg.formulation.value}")
        lines.append(f"  element pair  : {cfg.element.value}")
        lines.append(f"  viscous form  : {cfg.viscous_operator.value}")
        lines.append(f"  x-ends        : {cfg.streamwise_ends.value}")
    else:
        lines.append(f"  fvm coupling  : {cfg.fvm_coupling.value}")
    lines.append(f"  mesh          : {cfg.mesh_type.value} "
                 f"(cells: {cfg.cell_shape})")
    lines.append(f"  geometry      : {cfg.geometry.value}")
    lines.append(f"  Reynolds      : {cfg.reynolds:g}")
    lines.append(f"  time scheme   : {cfg.time_scheme.value}")
    lines.append(f"  turbulence    : {cfg.turbulence.value}"
                 + (f"  ({cfg.n_turbulence_equations} transport eq.)"
                    if cfg.n_turbulence_equations else ""))
    if cfg.physics:
        lines.append(f"  physics       : "
                     f"{', '.join(pm.value for pm in cfg.physics)}")
        lines.append(f"  coupling      : {cfg.coupling.value}")
    lines.append(f"  linear solver : {cfg.linear_solver.value}")
    lines.append("-" * 78)

    if not issues:
        lines.append("  VALID -- no issues found.")
    else:
        if errors:
            lines.append(f"  {len(errors)} ERROR(S) -- configuration rejected:")
            lines += [str(i) for i in errors]
            if warnings:
                lines.append("")
        if warnings:
            lines.append(f"  {len(warnings)} WARNING(S) -- run permitted, "
                         f"interpret with care:")
            lines += [str(i) for i in warnings]
    lines.append("=" * 78)
    return "\n".join(lines)


def _case_round_trip(verbose=True):
    """Callable gate: a case file reconstructs the case EXACTLY, and refuses junk.

    "Reproducible" has to mean the reconstructed object equals the original, not
    that the file parses.  Every enum here has a value string that differs from
    its member name -- ``ElementPair.P2_P1`` is ``"P2/P1"``, ``NumericalMethod.FEM``
    is ``"fem"`` -- so a round trip that resolved members by NAME would raise on
    the first field, and one that fell back to a default would succeed while
    quietly running a different case.  Equality is the only check that separates
    those two outcomes.

    The refusal half is the load-bearing one, for the reason recorded throughout
    this project: a loader that ignores what it does not understand passes every
    test built from data it wrote itself.
    """
    problems = []

    #  ---- exactness, across every field type the config carries ------------
    cases = [
        ("defaults", RunConfig()),
        ("FVM, plane channel", RunConfig(
            method=NumericalMethod.FVM, geometry=Geometry.PLANE_CHANNEL,
            fvm_coupling=FvmCoupling.SIMPLE, reynolds=100.0)),
        ("Taylor-Hood, transient, physics list", RunConfig(
            method=NumericalMethod.FEM, formulation=Formulation.MIXED,
            element=ElementPair.P2_P1, geometry=Geometry.BUBBLE_CHANNEL,
            time_scheme=TimeScheme.BDF2,
            physics=[PhysicsModule.LEVEL_SET, PhysicsModule.HEAT],
            coupling=CouplingStrategy.SEGREGATED, dt=1e-3)),
        ("turbulent, LES", RunConfig(
            turbulence=TurbulenceModel.VREMAN, reynolds=1e4,
            time_scheme=TimeScheme.GENERALIZED_ALPHA, rho_inf=0.5)),
        #  Every case above leaves ``viscous_operator`` at its default, so none
        #  of them would notice the enum being absent from the loader's tables --
        #  a default that survives by accident looks identical to one that
        #  round-trips.  This case sets it AWAY from the default for that reason,
        #  and it is the rule for adding any future enum here.
        ("non-default viscous operator", RunConfig(
            turbulence=TurbulenceModel.K_OMEGA_SST, reynolds=5e3,
            geometry=Geometry.PLANE_CHANNEL,
            mesh_type=MeshType.STRUCTURED_TRI,
            viscous_operator=ViscousOperator.STRESS_DIVERGENCE)),
    ]
    for label, cfg in cases:
        back = RunConfig.from_json(cfg.to_json())
        if back != cfg:
            diff = [f.name for f in dc_fields(RunConfig)
                    if getattr(back, f.name) != getattr(cfg, f.name)]
            problems.append(f"round trip changed {label}: fields {diff}")

    #  ---- refusal: each malformed input must raise -------------------------
    import json
    good = json.loads(RunConfig().to_json())

    def must_raise(label, mutate):
        d = dict(good)
        mutate(d)
        try:
            RunConfig.from_dict(d)
        except ConfigurationError:
            return True
        problems.append(f"accepted but must be refused: {label}")
        return False

    refusals = [
        ("an unknown field",
         lambda d: d.__setitem__("reynolds_number", 100.0)),
        ("a field name with a typo, shadowing a real one",
         lambda d: d.__setitem__("elemnt", "P2/P1")),
        ("an enum value that is not a member",
         lambda d: d.__setitem__("method", "finite_element")),
        ("a turbulence model that does not exist",
         lambda d: d.__setitem__("turbulence", "k_omega_sst_v2")),
        ("a physics list containing a non-member",
         lambda d: d.__setitem__("physics", ["level_set", "magic"])),
    ]
    n_refused = sum(1 for label, mut in refusals if must_raise(label, mut))

    ok = not problems
    if verbose:
        print("=" * 74)
        print(" CASE SERIALISATION GATE")
        print("=" * 74)
        print(f"  exact round trips  : {len(cases)}")
        print(f"  malformed refused  : {n_refused} of {len(refusals)}")
        for p in problems:
            print(f"  PROBLEM: {p}")
        print("-" * 74)
        print(f" CASE SERIALISATION GATE: {'PASSED' if ok else 'FAILED'}")
        print("=" * 74)
    return dict(passed=ok, n_cases=len(cases), n_refused=n_refused,
                n_refusals=len(refusals), problems=problems)


def _self_test(verbose=True):
    """Callable gate: the oracle DISCRIMINATES, in both directions.

    A rule set is only useful if it fires on what is wrong AND stays silent on
    what is right.  Testing only the first direction is the classic mistake: a
    rule that rejects everything passes every rejection test and is worthless.
    So each case below carries the verdict it MUST receive.

    The admissible cases are the load-bearing half.  Three of the Phase-6 rules
    were written with ``getattr(cfg, ..., None)`` guards against fields that did
    not exist, which made them silently unfirable -- caught only by asserting
    that a deliberately-bad configuration IS rejected.
    """
    must_reject = [
        ("penalty + Taylor-Hood",
         dict(formulation=Formulation.PENALTY, element=ElementPair.Q2_Q1,
              mesh_type=MeshType.STRUCTURED_QUAD,
              geometry=Geometry.BLOCK_CHANNEL)),
        ("unstabilised equal-order mixed",
         dict(formulation=Formulation.MIXED, element=ElementPair.P1_P1)),
        ("steady LES",
         dict(turbulence=TurbulenceModel.SMAGORINSKY,
              time_scheme=TimeScheme.STEADY, reynolds=10000.0)),
        ("loose FSI below the added-mass threshold",
         dict(physics=[PhysicsModule.FSI], time_scheme=TimeScheme.BDF2,
              mass_ratio=0.5, fsi_coupling="explicit")),
        ("structured quad on a curved boundary",
         dict(geometry=Geometry.CYLINDER_CHANNEL,
              mesh_type=MeshType.STRUCTURED_QUAD)),
        ("MHD outside the quasi-static regime",
         dict(physics=[PhysicsModule.MHD], magnetic_reynolds=10.0)),
        ("linear tolerance looser than the nonlinear one",
         dict(linear_solver=LinearSolver.GMRES_ILU, linear_tol=1e-3,
              tol_residual=1e-6)),
        #  ---- availability, as distinct from admissibility -----------------
        #  Each of these was ACCEPTED before femlib.capabilities existed.
        ("mixed formulation on a pair whose pressure space is not built",
         dict(formulation=Formulation.MIXED, element=ElementPair.Q2_P1DC,
              mesh_type=MeshType.STRUCTURED_QUAD,
              geometry=Geometry.BLOCK_CHANNEL)),
        ("a turbulence model the enum declares and no class implements",
         dict(turbulence=TurbulenceModel.VMS_LES, time_scheme=TimeScheme.BDF2,
              reynolds=5000.0)),
        ("a dead flag presented as a model variant (SA-neg)",
         dict(turbulence=TurbulenceModel.SA_NEG, reynolds=5000.0)),
        ("a turbulence closure on the FVM path, which has no nu_t hook",
         dict(method=NumericalMethod.FVM, geometry=Geometry.PLANE_CHANNEL,
              turbulence=TurbulenceModel.K_OMEGA_SST, reynolds=5000.0)),
        #  This case USED to belong here, and no longer does: the FVM path had no
        #  physical time derivative until fvm.transient was written. It now sits
        #  in must_accept, and moving it is what a capability registry is for --
        #  the rule did not change, the implementation did, and the test tracked
        #  it because the registry is the single place that records the fact.
        ("generalised-alpha on the FVM path, which implements BE and BDF2 only",
         dict(method=NumericalMethod.FVM, geometry=Geometry.PLANE_CHANNEL,
              time_scheme=TimeScheme.GENERALIZED_ALPHA)),
        ("a physics module on the FVM path, which carries none",
         dict(method=NumericalMethod.FVM, geometry=Geometry.BUBBLE_CHANNEL,
              physics=[PhysicsModule.LEVEL_SET], time_scheme=TimeScheme.BDF2)),
        ("an unstructured quadrilateral mesh, for which no generator exists",
         dict(mesh_type=MeshType.UNSTRUCTURED_QUAD,
              element=ElementPair.Q2_Q1, formulation=Formulation.MIXED)),
        ("monolithic coupling, which no physics module assembles",
         dict(physics=[PhysicsModule.HEAT],
              coupling=CouplingStrategy.MONOLITHIC)),
        #  ---- the viscous operator, which is a CORRECTNESS choice -----------
        #  These two are not about availability -- both operators are
        #  implemented.  They are refused because with a variable viscosity the
        #  Laplacian form is a consistent discretisation of a DIFFERENT equation:
        #  measured L2 order -0.04 against 3.04, with the error NOT falling under
        #  a 4x refinement.  See femlib.verification.operators.
        ("a turbulence closure with the Laplacian viscous form",
         dict(turbulence=TurbulenceModel.K_OMEGA_SST, reynolds=5000.0,
              geometry=Geometry.PLANE_CHANNEL,
              mesh_type=MeshType.STRUCTURED_TRI,
              viscous_operator=ViscousOperator.LAPLACIAN)),
        ("a level-set interface with the Laplacian viscous form, across which "
         "mu jumps by 100x in the Hysing benchmark",
         dict(physics=[PhysicsModule.LEVEL_SET], time_scheme=TimeScheme.BDF2,
              geometry=Geometry.BUBBLE_CHANNEL,
              viscous_operator=ViscousOperator.LAPLACIAN)),
        #  The end treatment, also a correctness choice.  Traction-free x-ends
        #  make the stress-divergence weak form impose ZERO WALL SHEAR there --
        #  measured 6.5e-2 against the exact parabola and not converging, versus
        #  2.8e-14 with the ends identified.
        ("stress-divergence with traction-free x-ends",
         dict(geometry=Geometry.PLANE_CHANNEL,
              mesh_type=MeshType.STRUCTURED_TRI,
              viscous_operator=ViscousOperator.STRESS_DIVERGENCE,
              streamwise_ends=StreamwiseEnds.TRACTION_FREE)),
    ]

    must_accept = [
        ("default configuration", dict()),
        ("Taylor-Hood, mixed, cylinder",
         dict(formulation=Formulation.MIXED, element=ElementPair.P2_P1,
              geometry=Geometry.CYLINDER_CHANNEL, mesh_size=0.02)),
        ("SUPG/PSPG equal order",
         dict(formulation=Formulation.SUPG_PSPG, element=ElementPair.P1_P1)),
        ("strongly-coupled FSI below the threshold",
         dict(physics=[PhysicsModule.FSI], time_scheme=TimeScheme.BDF2,
              mass_ratio=0.5, fsi_coupling="aitken")),
        ("quasi-static MHD",
         dict(physics=[PhysicsModule.MHD], magnetic_reynolds=1e-3)),
        #  ---- the availability rules must not over-reach --------------------
        #  A new rule that fires on everything would pass every must-reject case
        #  above and be worthless, which is why these five exist. The FVM entries
        #  matter most: the whole point of adding NumericalMethod is that the FVM
        #  path is a first-class choice, so its supported configurations must run
        #  without complaint.
        ("FVM at its defaults, on the geometry it is gated for",
         dict(method=NumericalMethod.FVM, geometry=Geometry.PLANE_CHANNEL)),
        ("FVM, steady, laminar, on the primary geometry",
         dict(method=NumericalMethod.FVM, geometry=Geometry.CYLINDER_CHANNEL,
              reynolds=20.0)),
        #  ---- the viscous operator rule must not over-reach ------------------
        #  It fires ONLY when mu actually varies.  These four confirm the three
        #  boundaries of that: a laminar constant-mu run keeps the Laplacian
        #  default; a turbulent or two-phase run passes once the operator is
        #  right; and FVM is exempt because its diffusion flux does not admit the
        #  decomposition at all.  Without them a rule that rejected every
        #  Laplacian selection would pass both new must-reject cases and be
        #  worthless.
        ("a laminar constant-viscosity run keeps the Laplacian default",
         dict(reynolds=20.0,
              viscous_operator=ViscousOperator.LAPLACIAN)),
        ("an LES model that WAS unreachable from the enum (Vreman)",
         dict(turbulence=TurbulenceModel.VREMAN, reynolds=5000.0,
              time_scheme=TimeScheme.BDF2,
              viscous_operator=ViscousOperator.STRESS_DIVERGENCE)),
        ("van Driest, likewise newly reachable",
         dict(turbulence=TurbulenceModel.SMAGORINSKY_VAN_DRIEST,
              reynolds=5000.0, time_scheme=TimeScheme.BDF2,
              viscous_operator=ViscousOperator.STRESS_DIVERGENCE)),
        ("k-omega SST on the FEM path, wall-resolved",
         dict(turbulence=TurbulenceModel.K_OMEGA_SST, reynolds=5000.0,
              geometry=Geometry.PLANE_CHANNEL,
              mesh_type=MeshType.STRUCTURED_TRI,
              viscous_operator=ViscousOperator.STRESS_DIVERGENCE)),
        ("a level set with the right operator",
         dict(physics=[PhysicsModule.LEVEL_SET], time_scheme=TimeScheme.BDF2,
              geometry=Geometry.BUBBLE_CHANNEL,
              viscous_operator=ViscousOperator.STRESS_DIVERGENCE)),
        #  ---- the end-treatment rule must not over-reach --------------------
        #  It must accept the two CORRECT pairings and stay silent on geometries
        #  that have no streamwise ends at all.  Without these, a rule that
        #  rejected every traction-free selection would pass the must-reject case
        #  above and be worthless.
        ("a periodic channel with the correct viscous operator -- the "
         "configuration the turbulent channel should use",
         dict(geometry=Geometry.PLANE_CHANNEL,
              mesh_type=MeshType.STRUCTURED_TRI,
              viscous_operator=ViscousOperator.STRESS_DIVERGENCE,
              streamwise_ends=StreamwiseEnds.PERIODIC)),
        ("traction-free ends with the LAPLACIAN form, which is what the channel "
         "gate used: legal because that form's natural condition happens to hold",
         dict(geometry=Geometry.PLANE_CHANNEL,
              mesh_type=MeshType.STRUCTURED_TRI,
              viscous_operator=ViscousOperator.LAPLACIAN,
              streamwise_ends=StreamwiseEnds.TRACTION_FREE)),
        ("an enclosed cavity, which has no streamwise ends to treat",
         dict(geometry=Geometry.LID_CAVITY,
              mesh_type=MeshType.STRUCTURED_QUAD,
              element=ElementPair.Q2_Q1, formulation=Formulation.MIXED,
              streamwise_ends=StreamwiseEnds.PERIODIC)),
        ("a transient FVM run -- newly admissible, see the note in must_reject",
         dict(method=NumericalMethod.FVM, geometry=Geometry.PLANE_CHANNEL,
              time_scheme=TimeScheme.BDF2)),
        ("FVM with PISO", dict(method=NumericalMethod.FVM,
                               geometry=Geometry.PLANE_CHANNEL,
                               fvm_coupling=FvmCoupling.PISO,
                               time_scheme=TimeScheme.BDF2)),
        ("FVM with PIMPLE", dict(method=NumericalMethod.FVM,
                                 geometry=Geometry.PLANE_CHANNEL,
                                 fvm_coupling=FvmCoupling.PIMPLE,
                                 time_scheme=TimeScheme.BACKWARD_EULER)),
    ]

    problems, n_fired = [], 0

    for label, kwargs in must_reject:
        issues = validate(RunConfig(**kwargs), raise_on_error=False)
        errs = [i for i in issues if i.severity == "error"]
        if not errs:
            problems.append(f"NOT rejected but should be: {label}")
        else:
            n_fired += len(errs)

    for label, kwargs in must_accept:
        issues = validate(RunConfig(**kwargs), raise_on_error=False)
        errs = [i for i in issues if i.severity == "error"]
        if errs:
            problems.append(f"rejected but should be admissible: {label} "
                            f"-> {errs[0].rule}")

    #  A rule with no reference is a preference wearing a citation's clothes.
    for rule in _RULES:
        if not (rule.__doc__ or "").strip():
            problems.append(f"{rule.__name__}: no docstring, so --explain "
                            f"cannot surface it")

    ok = not problems
    if verbose:
        print("=" * 74)
        print(" VALIDITY ORACLE GATE")
        print("=" * 74)
        print(f"  rules              : {len(_RULES)}")
        print(f"  must-reject cases  : {len(must_reject)}  "
              f"({n_fired} error(s) raised)")
        print(f"  must-accept cases  : {len(must_accept)}")
        for p in problems:
            print(f"  PROBLEM: {p}")
        print("-" * 74)
        print(f" VALIDITY ORACLE GATE: {'PASSED' if ok else 'FAILED'}")
        print("=" * 74)
    return dict(passed=ok, n_rules=len(_RULES),
                n_reject=len(must_reject), n_accept=len(must_accept),
                problems=problems)


if __name__ == "__main__":
    # A quick self-demonstration: the default configuration, then three
    # deliberately invalid ones, to show the oracle explaining itself.
    print(report(RunConfig()))

    print("\n\n### Deliberately invalid: penalty + Taylor-Hood ###")
    print(report(RunConfig(formulation=Formulation.PENALTY,
                           element=ElementPair.Q2_Q1,
                           mesh_type=MeshType.STRUCTURED_QUAD,
                           geometry=Geometry.BLOCK_CHANNEL)))

    print("\n\n### Deliberately invalid: steady LES ###")
    print(report(RunConfig(turbulence=TurbulenceModel.SMAGORINSKY,
                           time_scheme=TimeScheme.STEADY,
                           reynolds=10000.0)))

    print("\n\n### Deliberately invalid: unstabilised equal-order mixed ###")
    print(report(RunConfig(formulation=Formulation.MIXED,
                           element=ElementPair.P1_P1)))
